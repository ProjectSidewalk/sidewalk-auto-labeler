#!/usr/bin/env python3
"""
JSONL File Processor and HTTP POST Client for AI label predictions for Project Sidewalk.

This script reads a JSONL (JSON Lines) file produced by main.py, converts each record's
normalized detections to the pixel-coordinate label format expected by Project Sidewalk,
and sends the records via POST requests to a Project Sidewalk ingest endpoint.

Usage:
    python send_to_ps.py bend.jsonl --endpoint http://localhost:9000/ai/submitLabelsOnPano

Submission progress is tracked in a sidecar file (<file>.submitted) so a re-run resumes
where it left off instead of re-POSTing every line. The sidecar is line numbers only, so a
git-tracked <file>.submission.json records, per endpoint, what those lines were (sha256 and
byte length of the file) and how many went where; before POSTing anything the two are checked against
each other (see check_resume_state), and a campaign that moves from a test instance to
production starts the sidecar afresh rather than skipping the lines test already took.
"""

import argparse
import hashlib
import ipaddress
import json
import os
import re
import socket
import sys
import time
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from itertools import islice
from typing import Dict, Any, Optional, Set, Union
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv
from urllib3 import exceptions as urllib3_errors

import crosswalk_gate
import curb_ramp_model_guard
import position_check
import sent_corners
from detectors import (BORDER_EXCLUDE, DECODE_ARGMAX, OPERATIONAL_CONFIDENCE, PRECISION_FP32,
                       PRECISION_KEY, beyond_range_gate, borders_in_file, decodes_in_file,
                       on_camera_rig, precisions_in_file, ps_pixel, single_border,
                       single_decode)
from detectors.registry import (CROSSWALK, CURB_RAMP, HOLD_KEY, NO_CURB_RAMP, detections_of_type,
                                dry_run_only_types, provenance_for, ps_label_type,
                                record_types, spec_for, type_markers)

# Local secrets (e.g. PS_INTERNAL_API_KEY) from ./.env; real env vars win.
load_dotenv()

DEFAULT_ENDPOINT_URL = "http://localhost:9000/ai/submitLabelsOnPano"
MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = [2, 8]

# Project Sidewalk's pano_source enum (PanoSource in SidewalkWebpage). Legacy Stage-1
# records store streetlevel's raw source string ("launch", "scout", ...) instead; any
# value outside this set is GSV imagery. `panoramax` is listed ahead of the server: its
# enum value lands with SidewalkWebpage's Panoramax support, and until it does the server
# rejects such records — better than this script silently relabeling them as GSV.
PS_PANO_SOURCES = {"gsv", "mapillary", "infra3d", "panoramax"}

# What of a GSV record's `source_metadata` is submitted to PS (issue #23). PS stores the
# pano's `source_metadata` verbatim in pano_data.source_metadata, so a GSV pano sends only
# its imagery provenance: who uploaded it, when, and the capture elevation and country.
# The bulky context the JSONL also keeps (street_names, address, building_level(s),
# places, artworks, neighbors) stays in the run's results.jsonl. An allow-list, not a
# deny-list, so a field sources/gsv.py adds later stays out of the payload until it is
# named here. The streetlevel source string ('launch'/'scout'/'photos:...') rides along
# inside the blob as `source_detail`: the top-level key of that name is not read by PS.
# Mapillary and Panoramax blobs are provider provenance documents already and are sent
# unchanged.
PS_GSV_SOURCE_METADATA_KEYS = ('uploader', 'uploader_icon_url', 'upload_date',
                               'elevation', 'country_code')

# PS refuses a pano whose source_metadata serializes to more than this (UTF-8 bytes of the
# compact JSON; ExploreFormats.scala maxSourceMetadataBytes). The refusal is an HTTP 400 on
# the whole submission, which send_to_project_sidewalk treats as permanent, so the size is
# checked here, before the POST, where the message can say what is wrong.
PS_MAX_SOURCE_METADATA_BYTES = 64 * 1024


class CampaignComplete(Exception):
    """The guard proved there is nothing left to send; stop without POSTing anything.

    Deliberately NOT a ValueError: every guard refusal is a ValueError that
    ``--ignore-submission-guard`` downgrades to a warning and carries on from. This is the
    opposite case — the campaign is *finished*, and carrying on would re-POST it. The only
    way to reach it is a lost or truncated sidecar on a band the record shows complete, and
    there the override would be actively harmful, so it must not apply.
    """


def is_loopback(host: Optional[str]) -> bool:
    """True if `host` means this machine (loopback, or a local server's bind address), so a
    request to it never reaches the wire."""
    if not host:
        return False
    host = host.strip('[]').lower()          # strip the brackets of an IPv6 literal
    if host == 'localhost' or host.endswith('.localhost'):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False                          # a real hostname; resolving it is not our job
    # `0.0.0.0` / `::` are what a dev server binds to, and people paste the bind address
    # into --endpoint. As a destination they mean "this machine" too (or fail outright),
    # so like loopback they never put the key on the wire.
    return address.is_loopback or address.is_unspecified


def check_endpoint_security(endpoint_url: str, api_key: Optional[str]) -> None:
    """
    Refuse to send the internal API key in cleartext.

    The key is a *shared* Project Sidewalk secret (the server's INTERNAL_API_KEY), so a
    mistyped `--endpoint` that drops the 's' would leak it to every hop in between — and
    a leak is silent, since the request otherwise succeeds. Fail fast instead.

    Loopback is exempt (the request never leaves the machine), which keeps the default
    `http://localhost:9000` dev endpoint working. Sending no key over plain HTTP is also
    fine: there is nothing to protect, and deployments that don't require auth exist.

    Raises:
        ValueError: if a key would travel unencrypted to a remote host.
    """
    if not api_key:
        return
    parsed = urlparse(endpoint_url)
    if parsed.scheme == 'https' or is_loopback(parsed.hostname):
        return
    raise ValueError(
        f"Refusing to send the API key over {parsed.scheme or 'an unknown scheme'}:// to "
        f"remote host '{parsed.hostname}' — it would travel in cleartext. Use https://, "
        f"or unset the key's environment variable to submit without auth."
    )


def transform_pano(pano: Dict[str, Any]) -> Dict[str, Any]:
    """
    Map a Stage-1 pano block onto the field names and enum values the Project Sidewalk
    reader (PanoSubmission in SidewalkWebpage) expects. Tolerates legacy records
    produced before the field names were aligned with the server:

    - 'panorama_id' -> 'pano_id'
    - 'source' outside the pano_source enum (raw streetlevel strings) -> 'gsv', with the
      raw string kept under 'source_detail' when the record does not already carry one
      (issue #23: 'launch' vs 'scout' vs 'photos:...' is GSV's image-quality provenance,
      and coercing in place used to destroy it; GSV records since #23 carry it already)
    - links[].'target_gsv_panorama_id' -> 'target_pano_id'
    - 'links'/'history' are required (possibly empty) arrays server-side
    - a GSV pano's 'source_metadata' is cut down to PS_GSV_SOURCE_METADATA_KEYS plus
      'source_detail' (see that constant). Every one of those keys is present, None when
      the record lacks it, so a legacy GSV record (no source_metadata at all) still
      submits its source string. Mapillary/Panoramax source_metadata passes unchanged.

    PS reads 'source_metadata' and stores it verbatim in pano_data.source_metadata, capped
    at PS_MAX_SOURCE_METADATA_BYTES (checked by check_source_metadata_size, not here).
    Other keys the reader does not name (camera_make/model/type, the top-level
    source_detail and uploader, sequence_id, quality_score) are forwarded and ignored
    server-side: its reader (ExploreFormats.scala) is path-based.
    """
    pano = dict(pano)
    if 'panorama_id' in pano:
        pano['pano_id'] = pano.pop('panorama_id')
    if pano.get('source') not in PS_PANO_SOURCES:
        if pano.get('source') is not None:
            pano.setdefault('source_detail', pano['source'])
        pano['source'] = 'gsv'
    if pano['source'] == 'gsv':
        full = pano.get('source_metadata') or {}
        submitted = {key: full.get(key) for key in PS_GSV_SOURCE_METADATA_KEYS}
        submitted['source_detail'] = pano.get('source_detail')
        pano['source_metadata'] = submitted
    pano['links'] = [
        {
            "target_pano_id": link.get('target_pano_id', link.get('target_gsv_panorama_id')),
            "yaw_deg": link['yaw_deg'],
            "description": link.get('description'),
        } for link in pano.get('links') or []
    ]
    pano['history'] = pano.get('history') or []
    return pano


class SourceMetadataTooLarge(ValueError):
    """A pano's submitted source_metadata is over PS's cap; the record is not POSTed."""


def source_metadata_bytes(pano: Dict[str, Any]) -> int:
    """Size of a pano's source_metadata as PS measures it: UTF-8 bytes of compact JSON."""
    blob = pano.get('source_metadata')
    if blob is None:
        return 0
    return len(json.dumps(blob, separators=(',', ':'), ensure_ascii=False).encode('utf-8'))


def check_source_metadata_size(payload: Dict[str, Any]) -> None:
    """Refuse a payload PS would reject for its source_metadata size (HTTP 400).

    Raises:
        SourceMetadataTooLarge: when the blob is over PS_MAX_SOURCE_METADATA_BYTES.
    """
    size = source_metadata_bytes(payload['pano'])
    if size > PS_MAX_SOURCE_METADATA_BYTES:
        raise SourceMetadataTooLarge(
            f"pano {payload['pano'].get('pano_id')}: source_metadata is {size:,} bytes, over "
            f"Project Sidewalk's {PS_MAX_SOURCE_METADATA_BYTES:,}-byte cap, so the server "
            f"would refuse the whole record. Not POSTed. Trim what transform_pano sends "
            f"for this source (PS_GSV_SOURCE_METADATA_KEYS for GSV).")


RangeGate = Union[bool, float, None]


def range_gate_deg(label_type: str, range_gate: RangeGate = True) -> Optional[float]:
    """The range-gate cut, in degrees below the image horizon, that `range_gate` means for
    `label_type` (issue #192): True = the type's DetectorSpec.min_depression_deg (None when
    the type is ungated), False or None = no gate, a number = exactly that cut.

    0 is NOT "off": it is a horizon gate, which holds back every detection above the horizon.
    Use False or None for no gate. A negative number raises ValueError.

    A number is what a recount passes: the `range_gate_deg` a submission record says a
    campaign was sent under, so a later change to the spec cannot move what the record counts.

        >>> range_gate_deg('Crosswalk'), range_gate_deg('CurbRamp'), range_gate_deg('Crosswalk', None)
        (5.625, None, None)
    """
    return _spec_gate(spec_for(label_type), range_gate)


def _spec_gate(spec, range_gate: RangeGate) -> Optional[float]:
    """range_gate_deg for a DetectorSpec already in hand."""
    if range_gate is True:
        return spec.min_depression_deg
    if range_gate is False or range_gate is None:
        return None
    if range_gate < 0:
        raise ValueError(f"range_gate {range_gate!r}: a cut is degrees BELOW the horizon, so it "
                         f"cannot be negative (0 is a horizon gate; False or None is no gate)")
    return float(range_gate)


def transform_record(data: Dict[str, Any], min_confidence: Optional[float] = None,
                     max_confidence: Optional[float] = None,
                     mask_rig: bool = True, label_type: Optional[str] = None,
                     range_gate: RangeGate = True,
                     send_gate: Optional['crosswalk_gate.SendGate'] = None) -> Dict[str, Any]:
    """
    Convert a main.py JSONL record into the payload expected by Project Sidewalk.

    Detections at or above min_confidence are converted from normalized coordinates to
    pixel coordinates using the pano dimensions stored in the record, renamed
    'detections' -> 'labels'; the pano block is mapped onto the server's field names
    (see transform_pano). results.jsonl stores candidate peaks down to a storage floor
    below the operational threshold (see detectors/__init__.py); a record whose
    detections all fall below min_confidence still submits with empty labels — it is a
    processed "checked, nothing found" pano, not a droppable one. min_confidence None
    means the operational threshold of the type's DetectorSpec (0.30 for CurbRamp).

    max_confidence (exclusive) selects a BAND instead: only detections with
    min_confidence <= c < max_confidence. That is how a city already live at one
    threshold receives the labels a lower one adds (issue #20), without sending again the
    labels the server already holds. Only a server older than v11.19.0 takes one
    (check_band_server).

    mask_rig drops detections that are too steeply below the horizon to be on the street
    at all — they are on the camera vehicle (see detectors.on_camera_rig). Pass False only
    to reconstruct what a campaign that predates the mask actually sent; for anything
    being submitted now it stays on. It applies only to a type whose spec says the mask
    does (DetectorSpec.mask_rig).

    range_gate holds back far-field detections, shallower than the type's
    DetectorSpec.min_depression_deg below the image horizon (detectors.beyond_range_gate,
    issue #192): the server's placement is bounded near 23.85 m, so they would land far short
    of their target. True applies the spec's gate (none for an ungated type, such as
    CurbRamp); False (or None) reconstructs a campaign sent without it; a number applies
    exactly that cut, which is how a recount replays the `range_gate_deg` a submission record
    holds (see range_gate_deg). 0 is a horizon gate, not "off"; a negative number raises.

    label_type selects ONE type's payload from a record (issue #168): the server takes one
    labelType per AiLabelsSubmission, so a line that ran several detectors is sent as one
    payload per type (see split_record). The payload keeps only that type's detections,
    names that type, and carries that type's model provenance (registry.provenance_for).
    Without it, the record must be single-type and is transformed exactly as before #168;
    a multi-type record RAISES ValueError rather than sending every type under one name.

    send_gate is a loaded crosswalk_gate.SendGate: for a type whose spec names a send gate
    (DetectorSpec.send_gate; Crosswalk), every detection that passes the filters above is
    kept only if the gate keeps it (crosswalk_gate.SendGate.keeps, which raises when the gate
    holds no verdict for it). None sends the type ungated, which is how a campaign sent before
    the gate, or under --no-crosswalk-gate, is recounted. Ignored for a type without a gate,
    so CurbRamp is never touched.

    A detection carrying registry.HOLD_KEY (its reason, #220) is never sent; no flag overrides it.
    Only scripts/emit_nosidewalk.py writes the key.
    """
    if label_type is None:
        types = record_types(data)
        if len(types) > 1:
            raise ValueError(
                f"pano {(data.get('pano') or {}).get('panorama_id')} ran {types}, and Project "
                f"Sidewalk takes one label type per submission: transform it per type "
                f"(transform_record(..., label_type=T), or split_record), never as one.")
        spec = spec_for(types[0])
        detections = data['detections']
    else:
        spec = spec_for(label_type)
        detections = detections_of_type(data, label_type)
    if min_confidence is None:
        min_confidence = spec.operational_confidence
    mask_rig = mask_rig and spec.mask_rig
    gate = _spec_gate(spec, range_gate)
    modified_data = data.copy()
    modified_data['pano'] = transform_pano(data['pano'])
    # detectors.ps_pixel: x modulo width (a sub-cell decode under --border wrap can store x
    # just below 1.0, which would round to width -- one past the last column; a no-op for
    # every argmax record), y unwrapped and always < height.
    width, height = modified_data['pano']['width'], modified_data['pano']['height']
    gated = send_gate if spec.send_gate is not None else None
    pano_id = (data.get('pano') or {}).get('panorama_id')
    shipped = [
        detection for index, detection in enumerate(detections)
        if detection['confidence'] >= min_confidence
        and (max_confidence is None or detection['confidence'] < max_confidence)
        and not (mask_rig and on_camera_rig(detection['y_normalized']))
        and not beyond_range_gate(detection['y_normalized'], gate)
        and HOLD_KEY not in detection
        and (gated is None or gated.keeps(pano_id, index, detection))
    ]
    modified_data['labels'] = []
    for detection in shipped:
        pano_x, pano_y = ps_pixel(detection['x_normalized'], detection['y_normalized'],
                                  width, height)
        modified_data['labels'].append(
            {"pano_x": pano_x, "pano_y": pano_y, "confidence": detection['confidence']})
    modified_data.pop('detections', None)
    # Run-state markers, not part of the server's payload (#130). (detection_decode is the
    # same kind of key; dropping it is #129's to do, review N4.)
    modified_data.pop('detection_border', None)
    modified_data.pop(PRECISION_KEY, None)
    if label_type is not None:
        modified_data['label_type'] = label_type
        if 'models' in data:
            # The other types' models and the type list are the line's, not this payload's.
            modified_data.update(provenance_for(data, label_type))
            modified_data.pop('models', None)
            modified_data.pop('label_types', None)
            if label_type != CURB_RAMP:
                # The line-level decode marker describes the CurbRamp detector (#168); this
                # type's own decode rides in models[T], which is not this payload's to send.
                modified_data.pop('detection_decode', None)
    if spec.label_type != (label_type or types[0]):
        modified_data['label_type'] = spec.label_type   # CurbRampDINOv3 is PS's CurbRamp
    return modified_data


def split_record(data: Dict[str, Any], min_confidence: Optional[float] = None,
                 max_confidence: Optional[float] = None, mask_rig: bool = True,
                 range_gate: RangeGate = True) -> list:
    """[(label_type, payload)] for one record: one Project Sidewalk submission per type
    whose detector ran on the pano (registry.record_types), in sorted type order.

    A line in the pre-#168 format (no `label_types` key: every CurbRamp-only run) goes
    through the untyped transform, so its one payload is byte for byte what it always was.
    A type with nothing to send still gets its payload: "checked for T, nothing found" is
    what the server records for that type on that pano.

    min_confidence None means each type's own operational threshold; a value applies to
    every type (an explicit --min-confidence wins over the per-type defaults). range_gate
    True applies each type's own gate (transform_record).
    """
    if 'label_types' not in data:
        return [(record_types(data)[0],
                 transform_record(data, min_confidence, max_confidence, mask_rig,
                                  range_gate=range_gate))]
    return [(t, transform_record(data, min_confidence, max_confidence, mask_rig, label_type=t,
                                 range_gate=range_gate))
            for t in record_types(data)]


# AiController.submitAiLabel's 500 body: the write failed and the transaction kept nothing.
PS_FAILED_WRITE_MESSAGE = 'Failed to save AI label data.'


class OutcomeUnknown(Exception):
    """An attempt at a POST may have been saved, and no later one settled whether it was."""


class LiveLabelsConflict(ValueError):
    """PS answered 409: the pano already holds live AI labels of the submitted type."""


def landed_on_earlier_attempt(response: requests.Response, payload: Dict[str, Any]) -> bool:
    """Whether PS's 409 describes exactly this payload's labels (see send_to_project_sidewalk).

    Example body: {"pano_id": "abc", "label_type": "CurbRamp", "existing_label_count": 3, ...}
    """
    try:
        body = response.json()
        count = body['existing_label_count']
        return (body['pano_id'] == payload['pano']['pano_id']
                and body['label_type'] == (payload.get('label_type') or CURB_RAMP)
                and type(count) is int and count == len(payload['labels']) > 0)
    except (ValueError, KeyError, TypeError):
        return False


def nothing_was_saved(answer) -> bool:
    """Whether to take a failed attempt as having written nothing, so that a later 409
    is not read as its echo.

    True for a connection that was never made (a connect timeout, a refused connection, a
    failed name lookup, of the server or of a proxy), for a request that could not even be
    built, and for PS's own 500, whose transaction keeps nothing. A read timeout, a dropped
    connection or a proxy's 5xx is False: the request may have been saved.

    An SSLError is True as well. It is nearly always a failed handshake, before any request
    left, but a corrupt TLS record in the reply raises it too, after PS may have saved. The
    409 is then an error and the line needs adding to the sidecar by hand, which is louder
    than counting a line as sent that never was.
    """
    if isinstance(answer, requests.exceptions.RequestException):
        if isinstance(answer, (requests.exceptions.ConnectTimeout,
                               requests.exceptions.SSLError,
                               requests.exceptions.InvalidJSONError, ValueError)):
            return True
        # requests has no class of its own for a refused connection or a failed lookup: both
        # are a plain ConnectionError around urllib3's MaxRetryError, whose reason tells
        # (NameResolutionError is a NewConnectionError).
        reason = getattr(answer.args[0] if answer.args else None, 'reason', None)
        # Behind a proxy these are wrapped once more, and so is a connection dropped after the
        # proxy took the request, so judge the original error.
        if isinstance(reason, urllib3_errors.ProxyError):
            reason = reason.original_error
        return isinstance(reason, (urllib3_errors.NewConnectionError,
                                   urllib3_errors.ConnectTimeoutError,
                                   urllib3_errors.SSLError))
    try:
        return (answer.status_code == 500
                and answer.json().get('message') == PS_FAILED_WRITE_MESSAGE)
    except (ValueError, AttributeError):
        return False


def send_to_project_sidewalk(
    payload: Dict[str, Any], endpoint_url: str, api_key: Optional[str] = None
) -> Optional[requests.Response]:
    """
    Send a POST request with JSON data to the specified PS endpoint, retrying on
    transient failures.

    Args:
        payload: The transformed JSON data to send in the POST request.
        endpoint_url: The target endpoint URL.
        api_key: Optional Project Sidewalk internal API key. When provided, it is sent as an
            ``Authorization: Bearer`` header so the request can authenticate to the ingest endpoint.

    Returns:
        The response object if successful, None if the labels were certainly not saved.
        Raises OutcomeUnknown when it gives up and an attempt may have been saved. Retries up to
        MAX_ATTEMPTS times with backoff on connection errors and 5xx responses; 4xx
        responses are treated as permanent and not retried, with one exception:

        PS answers 409 when the pano already holds live AI labels of this type
        (SidewalkWebpage#5382, v11.19.0). If an earlier attempt of THIS call got no clear
        answer (a read timeout, a dropped connection, a proxy's 5xx; not a connection that was
        never made, nor PS's own 500: nothing_was_saved), that attempt may have been
        saved, and the 409 is how the retry finds out. When the 409 names this pano and type
        and exactly as many labels as we sent, the 409 response is returned as a success
        (landed_on_earlier_attempt), so the line reaches the sidecar. (requests.Response is
        falsy for a 4xx: test the result with ``is not None``.) A 409 that does not match after
        such an attempt raises OutcomeUnknown: the retry wrote nothing, but the live labels may
        be the earlier attempt's. Any other 409 raises LiveLabelsConflict: nothing was written.
        Resending with PS's ``overwrite`` flag would retire the live labels, so this never sets it.
        A band's caller must not trust the returned 409 (process_jsonl_file does not): the
        pano's base labels alone can match the count sent.
    """
    # The last word on a type that is only a proposal (#220), whatever let the payload get here.
    if dry_run_only_types(payload):
        raise ValueError(f"{', '.join(dry_run_only_types(payload))} labels may only be dry-run "
                         f"(detectors.registry.DRY_RUN_ONLY): sending them is not approved.")

    headers = {
        'Content-Type': 'application/json',
        'Accept': 'application/json'
    }
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'

    unclear_attempt = False   # an earlier try may have been saved without us hearing so
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.post(
                endpoint_url,
                json=payload,
                headers=headers,
                timeout=30
            )

            if response.status_code == 200:
                return response

            # Print the error response body for diagnosis.
            try:
                print(json.dumps(response.json(), indent=2))
            except json.JSONDecodeError:
                print(response.text)

            if (response.status_code == 409 and unclear_attempt
                    and landed_on_earlier_attempt(response, payload)):
                return response   # the caller says what it makes of it

            if response.status_code == 409 and unclear_attempt:
                raise OutcomeUnknown(
                    "an attempt got no clear answer, and PS refused the retry (HTTP 409): the pano "
                    "holds live AI labels of this type, which may be that attempt's or from "
                    "elsewhere. If they are from elsewhere, PS will refuse this line again on the "
                    "next run, which does no harm. Do not resend it with overwrite=true: that "
                    "retires the live labels")
            if response.status_code == 409:
                raise LiveLabelsConflict("PS already holds live AI labels of this type on this "
                                         "pano and refused the submission; nothing was written")

            # 4xx means the payload or auth is wrong; retrying won't help.
            if 400 <= response.status_code < 500:
                print(f"Permanent error (HTTP {response.status_code}); not retrying.")
                break
            unclear_attempt = unclear_attempt or not nothing_was_saved(response)

        except requests.exceptions.RequestException as e:
            unclear_attempt = unclear_attempt or not nothing_was_saved(e)
            print(f"Error sending POST request (attempt {attempt}/{MAX_ATTEMPTS}): {e}")

        if attempt < MAX_ATTEMPTS:
            backoff = RETRY_BACKOFF_SECONDS[attempt - 1]
            print(f"Retrying in {backoff}s...")
            time.sleep(backoff)

    if unclear_attempt:
        raise OutcomeUnknown("an attempt got no clear answer, and no later one settled it")
    return None


# A sidecar holds one line number per line. While a line is being POSTed its number is there as
# "12?": written and synced BEFORE the request, and settled after it by overwriting that one "?"
# with a newline, which needs no new space. So a full disk stops the run before the POST, and
# whatever a kill leaves behind names the line that may be live. A finished sidecar holds only
# numbers, and a reader that doesn't know the mark raises on it (int) instead of skipping it.

def _sidecar_lines(sidecar_path: Path) -> tuple:
    """(the line numbers the sidecar holds, every other non-blank line of it). A last line with
    no newline is one of the others: it may be the first digits of a longer number."""
    if not sidecar_path.exists():
        return set(), []
    *lines, torn = [raw.strip().decode('utf-8', 'replace')
                    for raw in sidecar_path.read_bytes().split(b'\n')]
    numbers = {line for line in lines if re.fullmatch('[0-9]+', line)}
    others = [line for line in lines if line and line not in numbers] + ([torn] if torn else [])
    return {int(n) for n in numbers}, others


def load_submitted_lines(sidecar_path: Path) -> Set[int]:
    """The line numbers the sidecar says were sent. Not a line still in flight ("12?")."""
    return _sidecar_lines(sidecar_path)[0]


def check_sidecar_settled(sidecar_path: Path, input_file: Path, label_type: str,
                          min_confidence: float, max_confidence: Optional[float] = None) -> None:
    """Refuse (ValueError) a sidecar with a line still in flight, cut short or unreadable. Only
    a person can tell whether that line is live, so --ignore-submission-guard does not cover it.
    The label type and the confidences are the campaign's: what to look for on the server."""
    for odd in _sidecar_lines(sidecar_path)[1]:
        pano_id = None
        if re.fullmatch('[1-9][0-9]*[?]', odd):
            number = int(odd[:-1])
            with open(input_file, 'rb') as f:
                pano_id = pano_id_of(next(islice(f, number - 1, None), b''))
        if pano_id is not None:
            labels = count_labels(input_file, {number}, min_confidence, max_confidence,
                                  label_type=label_type)
            what = f"{ps_label_type(label_type)} labels" + ("" if max_confidence is None else
                                             f" of the {band_key(min_confidence, max_confidence)} band")
            raise ValueError(
                f"line {number} of {input_file.name} (pano {pano_id}) was being sent when a run "
                f"stopped, so it may or may not be live ('{odd}' in {sidecar_path}). " + (
                    f"Look for that pano's AI {what} on the server (pano_id in its "
                    f"/v3/api/rawLabels); other AI labels there don't count: compare pano_x and "
                    f"pano_y with what --dry-run prints for the line. The line sends up to "
                    f"{labels}. If they are there, change '{odd}' to '{number}'; if not, delete "
                    f"it, and the line is sent again. Then re-run." if labels else
                    f"It has no {what} to send, so there is nothing to look for and sending it "
                    f"again does no harm: delete '{odd}', then re-run."))
        if re.fullmatch('[0-9]+', odd):
            raise ValueError(
                f"{sidecar_path} ends in '{odd}' with no newline. If you added that line by hand, "
                f"add the newline. Otherwise an older version was cut short while it wrote down a "
                f"line that IS live: the next one sent after the number above it, whose number "
                f"starts with '{odd}'. Complete it, then re-run.")
        raise ValueError(
            f"{sidecar_path} has a line '{odd}', which is no line number of {input_file.name}. If "
            f"it is only a mark cut short ('?' alone, or digits and several '?'), its line was "
            f"not sent: delete it. Otherwise correct it. Then re-run.")


class SidecarNotWritten(Exception):
    """A line, its mark or its removal may not have reached the sidecar."""


def open_sidecar(sidecar_path: Path):
    """The sidecar, open for append_to_sidecar and settle. Unbuffered, so a failed write is seen
    at once. Not in append mode, where the "?" could not be overwritten."""
    sidecar_path.touch()
    return open(sidecar_path, 'r+b', buffering=0)


def _overwrite(sidecar, at: int, data: bytes) -> None:
    sidecar.seek(at)
    if sidecar.write(data) != len(data):
        raise OSError("only part of the line was written")


def append_to_sidecar(sidecar, line: str) -> None:
    """Append one line, on disk when this returns. Raises SidecarNotWritten if it is not, with
    the file cut back to what it was. "?"s take up the space first, so that a write cut short
    never leaves the "1" of "12", which would read as a line number."""
    start = None
    try:
        start = sidecar.seek(0, os.SEEK_END)
        for text in ('?' * len(line), line):
            _overwrite(sidecar, start, f"{text}\n".encode())
        os.fsync(sidecar.fileno())
    except OSError as e:
        with suppress(OSError):
            if start is not None:
                sidecar.truncate(start)
        raise SidecarNotWritten(str(e)) from e


def settle(sidecar, mark: str, landed: bool) -> None:
    """Turn the "12?" that ends the sidecar into "12" (landed), or remove it. Raises
    SidecarNotWritten if that may not have reached the disk."""
    data = f"{mark}\n".encode()
    try:
        start = sidecar.seek(-len(data), os.SEEK_END)
        if sidecar.read() != data:
            raise OSError("another process is writing to it")
        if landed:
            _overwrite(sidecar, start + len(data) - 2, b'\n')
            with suppress(OSError):     # else a blank line stays, which every reader skips
                sidecar.truncate(start + len(data) - 1)
        else:
            sidecar.truncate(start)
        os.fsync(sidecar.fileno())
    except OSError as e:
        raise SidecarNotWritten(str(e)) from e


SUBMISSION_RECORD_SUFFIX = ".submission.json"


def submission_record_path(file_path: str) -> Path:
    """Path of a campaign's submission record, beside the JSONL and its `.submitted` sidecar."""
    return Path(f"{file_path}{SUBMISSION_RECORD_SUFFIX}")


def band_key(min_confidence: float, max_confidence: float) -> str:
    """The name a band campaign goes by in the record and in its sidecar: '0.3-0.55'."""
    return f"{min_confidence:g}-{max_confidence:g}"


def sidecar_path_for(file_path: str, min_confidence: float,
                     max_confidence: Optional[float]) -> Path:
    """The resume sidecar: `<file>.submitted` for a whole-file campaign, or
    `<file>.band-<min>-<max>.submitted` for a band campaign, so a band never touches the
    line numbers the base campaign recorded."""
    if max_confidence is None:
        return Path(f"{file_path}.submitted")
    return Path(f"{file_path}.band-{band_key(min_confidence, max_confidence)}.submitted")


def type_sidecar_path(file_path: str, label_type: str) -> Path:
    """The resume sidecar of ONE label type of a multi-type file (issue #168):
    `<file>.type-<T>.submitted`, plain line numbers like every other sidecar. A line is
    finished when the sidecar of every type that ran on it holds it; a line with only some
    types sent is half-sent, and its pano is already live (position_check.campaigns_for)."""
    return Path(f"{file_path}.type-{label_type}.submitted")


def file_label_types(input_file: Path) -> list:
    """The sorted union of registry.record_types over the file's parseable lines: which
    label types the file carries. One type means the file submits exactly as before #168
    (one POST per line, `<file>.submitted`); several mean one POST per (line, type) and one
    sidecar per type. A file with no parseable line reads as ['CurbRamp']."""
    types = set()
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    types.update(record_types(json.loads(line)))
                except (ValueError, AttributeError, TypeError):
                    continue  # reported per line by the send loop
    return sorted(types) or [CURB_RAMP]


def dry_run_only_in_file(input_file: Path) -> list:
    """The types in the file that may only be dry-run (registry.dry_run_only_types over every
    parseable line; a line that does not parse is never sent)."""
    found = set()
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                found.update(dry_run_only_types(json.loads(line)))
            except ValueError:
                continue
    return sorted(found)


def hash_and_count(input_file: Path) -> tuple:
    """(sha256 of the bytes, number of non-blank lines, byte length) of the JSONL.

    The hash is what ties the line-numbered sidecar to the file it was written against; the
    count is what a complete campaign's sidecar reaches, so the record can say how far there
    is still to go. Lines are counted the way the submit loop reads them (text mode, blank
    lines skipped), so the two can't disagree over a trailing newline or a stray blank. The
    byte length is what later makes an APPEND provable rather than indistinguishable from an
    edit (see append_check); it is counted from the same read as the hash, so the two always
    describe the same bytes.
    """
    digest = hashlib.sha256()
    size = 0
    with open(input_file, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
            size += len(chunk)
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = sum(1 for line in f if line.strip())
    return digest.hexdigest(), lines, size


def hash_prefix(input_file: Path, length: int) -> tuple:
    """(sha256, non-blank lines, ends-with-newline) of the file's first `length` bytes - the
    recorded prefix an append check has to re-hash.

    Counting is bytewise (split on b'\\n', ASCII-blank lines skipped) where hash_and_count
    reads text (universal newlines, Unicode whitespace). For a UTF-8 JSONL the two agree;
    where they could not - a lone \\r as a line break, a line of exotic whitespace - the
    append check compares this count against the recorded one and REFUSES on any
    disagreement, so the difference can only ever fail closed. A file shorter than `length`
    (it shrank under us) hashes fewer bytes and so fails the digest comparison, which is the
    same refusal.
    """
    digest = hashlib.sha256()
    lines, read, carry = 0, 0, b''
    with open(input_file, 'rb') as f:
        while read < length:
            chunk = f.read(min(1 << 20, length - read))
            if not chunk:
                break
            read += len(chunk)
            digest.update(chunk)
            parts = (carry + chunk).split(b'\n')
            carry = parts.pop()
            lines += sum(1 for part in parts if part.strip())
    if carry.strip():
        lines += 1
    return digest.hexdigest(), lines, not carry


def hash_through_lines(input_file: Path, lines: int) -> tuple:
    """(sha256, byte length, blank-inclusive sha256, blank-inclusive byte length) of the
    file's first `lines` non-blank lines - i.e. of the prefix a submission record with
    `total_lines` but no `total_bytes` describes. All four are None if the file holds fewer
    non-blank lines than that.

    This is the migration tool for a record written before `total_bytes` existed
    (`--prefix-digest N`): if the digest it prints matches the record's `sha256`, the
    already-submitted region is intact and the length beside it is the `total_bytes` to add
    to the record by hand. Counted bytewise, exactly as hash_prefix counts.

    Two candidates, because `lines` alone cannot say where the recorded file ENDED. A record
    always describes a whole file (hash_and_count hashes all of it), so a file that ended
    with blank line(s) has them inside its recorded digest while a count of non-blank lines
    stops short of them. The second pair therefore extends to the last blank line that
    follows the Nth non-blank one; it is (None, None) when no blank line follows, which is
    every file main.py wrote. Match whichever digest the record holds.
    """
    digest = hashlib.sha256()
    count, size = 0, 0
    with open(input_file, 'rb') as f:
        for raw in f:
            digest.update(raw)
            size += len(raw)
            if raw.strip():
                count += 1
                if count == lines:
                    break
        else:
            return None, None, None, None
        through_lines, through_bytes = digest.hexdigest(), size
        for raw in f:                        # ...and any blank tail the record would cover
            if raw.strip():
                break
            digest.update(raw)
            size += len(raw)
    if size == through_bytes:
        return through_lines, through_bytes, None, None
    return through_lines, through_bytes, digest.hexdigest(), size


def pano_id_of(raw: bytes) -> Optional[str]:
    """The `panorama_id` of one raw JSONL line, or None if the line can't yield one."""
    try:
        pano = (json.loads(raw.decode('utf-8-sig')) or {}).get('pano') or {}
        return pano.get('panorama_id') or pano.get('pano_id')
    except (ValueError, AttributeError, UnicodeDecodeError):
        return None


def repeated_pano_ids(input_file: Path, prefix_bytes: int) -> tuple:
    """(first repeated panorama_id, appended lines repeating one, appended lines read,
    appended lines that yield no id at all).

    New BYTES are not new PANOS. A gap-fill only fetches ids the run never processed, so the
    appended region of a genuine append is disjoint from the submitted one - while a doubled
    file, or a re-run after the gitignored `already_processed.txt` was lost, appends panos
    that are already live on the server. The sidecar cannot see that: its line numbers still
    line up, so every repeat would be POSTed a second time and duplicate its labels.

    One streaming pass with a set of the prefix's ids. `prefix_bytes` is known to end on a
    line boundary by the time this runs, so no line straddles the two regions. An appended
    line that yields no id is counted separately and refused by the caller: an unparseable
    one is only an error line the submit loop never sidecars, but a `pano` block WITHOUT a
    `panorama_id` transforms and POSTs happily (as `pano_id: null`) while being invisible
    here - the one shape that could let "new bytes" outrun "new panos". In the prefix the
    same line is simply not a known id, which can only make the check stricter.
    """
    seen, first, repeats, appended, idless, offset = set(), None, 0, 0, 0, 0
    with open(input_file, 'rb') as f:
        for raw in f:
            in_prefix = offset < prefix_bytes
            offset += len(raw)
            if not raw.strip():
                continue
            pano_id = pano_id_of(raw)
            if in_prefix:
                if pano_id is not None:
                    seen.add(pano_id)
                continue
            appended += 1
            if pano_id is None:
                idless += 1
            elif pano_id in seen:
                repeats += 1
                if first is None:
                    first = pano_id
    return first, repeats, appended, idless


def recorded_line_count(record: Dict[str, Any], endpoint: str, band: Optional[str],
                        label_type: Optional[str]) -> int:
    """How many lines the record says one campaign sent: the endpoint's own (the default), one
    of its bands', or one label type's of a multi-type file."""
    state = (record.get('endpoints') or {}).get(endpoint) or {}
    if band is not None:
        state = (state.get('bands') or {}).get(band) or {}
    elif label_type is not None:
        state = (state.get('types') or {}).get(label_type) or {}
    return state.get('submitted_lines') or 0


class UnclaimedLines(ValueError):
    """A sidecar with more lines than its endpoint is recorded to have, while another endpoint
    has a count, and nothing else wrong. The sidecar does not say where a line went, so a person
    has to: --ignore-submission-guard on this refusal means "to this endpoint", and the run then
    credits them. `credit` = {the record field that is behind: "from N to M"}."""

    def __init__(self, message: str, credit: Dict[str, str]):
        super().__init__(message)
        self.credit = credit


def unclaimed_lines(sidecar_path: Path, record_path: Path, held: int, already: int, endpoint: str,
                    elsewhere: list, field: str, campaign: str = "") -> UnclaimedLines:
    others = ', '.join(elsewhere)
    return UnclaimedLines(
        f"{sidecar_path.name} holds {held} line(s) but {record_path.name} says only {already} "
        f"{campaign}went to {endpoint}, and {others} has a count too. If the other lines went to "
        f"{endpoint} (a run there was killed), or you added them by hand as a refusal said, leave "
        f"the sidecar where it is (moving it would send them again) and, with the options they "
        f"were sent with, pass --ignore-submission-guard on this one run, which sends only the "
        f"rest and raises \"{field}\" of {endpoint} in {record_path.name} from {already} to "
        f"cover them. If they went to {others}, they would never reach this server: move the "
        f"sidecar aside (e.g. rename it {sidecar_path.name}.staging), so that {endpoint} starts "
        f"from line 1; the record keeps the other count.", {field: f"from {already} to {held}"})


def check_repeated_panos(input_file: Path, campaigns: list, band: Optional[str]) -> None:
    """Refuse (ValueError) a file that would send one pano twice in a campaign: an unsent line
    whose panorama_id an earlier line already has. PS is insert-only, so the second copy would
    duplicate the pano's labels (or be answered 409, and the campaign never complete).

    main.py wrote such a file when a run was resumed after `already_processed.txt` was lost,
    or after a crash between a record and its cache entry. append_check compares appended
    lines with submitted ones; this compares every line with every other.

    `campaigns` is [(label type or None, the lines its sidecar says were sent, sidecar path)],
    one per type of a multi-type file: two lines that ran different types on a pano repeat
    nothing. Repeats that were sent are left alone, so a campaign can always go on; the
    message says how to finish one that was started (its file cannot change any more). The
    first line of a pano never counts as the repeat, even when a later copy is in the sidecar:
    that is what a copy marked done by hand looks like.
    """
    where: Dict[Any, Dict[str, list]] = {t: {} for t, _, _ in campaigns}
    with open(input_file, 'rb') as f:
        for line_number, raw in enumerate(f, 1):
            pano_id = pano_id_of(raw) if raw.strip() else None
            if pano_id is None:
                continue
            types = where if None in where else record_types(json.loads(raw))
            for t in where:
                if t in types:
                    where[t].setdefault(pano_id, []).append(line_number)
    repeats: Dict[str, list] = {}
    unsent: Dict[Any, list] = {}
    for t, lines, _ in campaigns:
        for pano_id, at in where[t].items():
            pending = [n for n in at[1:] if n not in lines]
            if pending:
                repeats[pano_id] = sorted({*at, *repeats.get(pano_id, [])})
                unsent.setdefault(t, []).extend(pending)
    if not repeats:
        return
    named = ', '.join(f"{pid} (lines {', '.join(map(str, at))})"
                      for pid, at in list(repeats.items())[:5])
    if band is None and not any(lines for _, lines, _ in campaigns):
        drop = sorted({n for numbers in unsent.values() for n in numbers})
        fix = (f"Nothing has been sent here yet: send a copy of the file, under a new name, "
               f"without line(s) {', '.join(map(str, drop[:20]))}{', ...' if len(drop) > 20 else ''} "
               f"(keep only the first line of each pano).")
    else:
        fix = "This campaign has started, so do not edit the file. To finish it:"
        for t, lines, path in campaigns:
            if t not in unsent:
                continue
            fix += (f" add the line number(s) {', '.join(map(str, sorted(unsent[t])))} to "
                    f"{path.name}, one per line, which marks those copies done unsent;")
        fix = fix.rstrip(';') + ", then re-run."
    raise ValueError(
        f"{len(repeats)} pano(s) are on more than one line of {input_file.name}: {named}"
        f"{', ...' if len(repeats) > 5 else ''}. PS is insert-only, so sending a pano twice "
        f"duplicates its labels. {fix} --ignore-submission-guard overrides, and sends every "
        f"copy.")


def append_check(record: Dict[str, Any], input_file: Path, total_lines: int,
                 total_bytes: int) -> tuple:
    """Is this file's changed hash explained by a PURE APPEND to the recorded content?

    Issue #59: `main.py --gap-fill-only` (#32) adds panos to the end of a results.jsonl that
    may already be submitted, and "submit, then gap-fill, then submit the rest" is the
    expected sequence for the GSV runs. An append leaves every recorded line at the line
    number the sidecar holds for it, so resuming is exactly right - but a whole-file hash
    cannot tell that from an edit. The recorded byte length can: re-hash exactly that many
    bytes and compare against the recorded digest.

    Fail-closed. Anything that leaves the already-submitted region in doubt is NOT an
    append: a record with no length (written before this check existed), a file that is
    shorter or the same size, a prefix that no longer hashes the same, a prefix whose last
    line has no newline (so the added bytes ran onto it instead of starting a new line), or
    a prefix whose line count is missing from the record or disagrees with it. Nor is new
    bytes enough: every appended line must name a pano this file has not submitted before
    (see repeated_pano_ids).

    Returns:
        (note, reason): exactly one is not None. `note` is the "N new line(s)" line to print
        when the append is proven; `reason` says why it could not be, for the refusal.
    """
    recorded_bytes = record.get('total_bytes')
    recorded_lines = record.get('total_lines')
    recorded_digest = record.get('sha256')
    if not isinstance(recorded_bytes, int) or isinstance(recorded_bytes, bool) or recorded_bytes <= 0:
        migrate = (
            f"Check the recorded prefix with `python send_to_ps.py {input_file.as_posix()} "
            f"--prefix-digest {recorded_lines}`; if the sha256 it prints is the record's, add "
            f'its byte length to the record as "total_bytes" and re-run under the normal guard. '
            f"Prefer that to --ignore-submission-guard, which also silences the lost-sidecar "
            f"and wrong-endpoint checks for this run."
            if isinstance(recorded_lines, int) else
            "The record has no total_lines either, so there is no prefix to check at all: "
            "repair the record by hand (`git log` on it) rather than submitting against it.")
        return None, (
            f"the record predates the append check, so it carries no byte length "
            f"(`total_bytes`) and a pure append - what a gap-fill does - cannot be told from "
            f"an edit. {migrate}")
    if total_bytes <= recorded_bytes:
        verb = "truncated" if total_bytes < recorded_bytes else "edited in place"
        return None, (f"the file is {total_bytes} bytes against the {recorded_bytes} recorded, "
                      f"so it was {verb}, not appended to.")
    prefix_digest, prefix_lines, ends_with_newline = hash_prefix(input_file, recorded_bytes)
    if prefix_digest != recorded_digest:
        return None, (f"its first {recorded_bytes} bytes no longer hash to the recorded digest "
                      f"({prefix_digest[:12]}... != {str(recorded_digest)[:12]}...), so the "
                      f"already-submitted records were edited, not merely appended to.")
    if not ends_with_newline:
        return None, (f"the recorded {recorded_bytes} bytes do not end with a newline, so what "
                      f"was added ran onto the last submitted record instead of starting a new "
                      f"line.")
    if not isinstance(recorded_lines, int) or isinstance(recorded_lines, bool):
        return None, (f"the record carries a byte length but no line count, so the {prefix_lines} "
                      f"line(s) in the recorded {recorded_bytes} bytes cannot be checked against "
                      f"it; repair the record by hand rather than submitting against it.")
    if prefix_lines != recorded_lines:
        return None, (f"the recorded {recorded_bytes} bytes hold {prefix_lines} line(s) but the "
                      f"record says {recorded_lines}, so the record does not describe them.")
    repeated, repeats, appended, idless = repeated_pano_ids(input_file, recorded_bytes)
    if repeats:
        return None, (f"the bytes are new but the panos are not - {repeats} of the {appended} "
                      f"appended line(s) carry a panorama_id the submitted region already "
                      f"holds (first: {repeated}). A gap-fill only fetches ids the run never "
                      f"processed, so a real append is disjoint; this is a doubled file, or a "
                      f"re-run after `already_processed.txt` was lost, and submitting it would "
                      f"POST those panos a second time and duplicate their labels.")
    if idless:
        return None, (f"{idless} of the {appended} appended line(s) name no pano - an "
                      f"unparseable line (a partial write, which the submit loop would only "
                      f"log), or a pano block with no panorama_id, which POSTs as pano_id "
                      f"null. Either way it cannot be checked against what is already live, "
                      f"so the append is not provably new. Repair or drop those lines.")
    return (f"{input_file.name} has GROWN since the recorded submission: its first "
            f"{prefix_lines} line(s) are byte-for-byte unchanged and {appended} new line(s) "
            f"were appended, none repeating a panorama_id already submitted (a gap-fill, "
            f"issue #32). The sidecar's line numbers still index the same records, so this is "
            f"an ordinary resume: the new lines are submitted and the record is rewritten with "
            f"the new hash and length."), None


def canonical_endpoint(endpoint_url: str) -> str:
    """The form an endpoint is recorded under: scheme and host lower-cased, no trailing slash.

    The record is keyed by endpoint, so `https://HOST/ai/submitLabelsOnPano/` and the same URL
    without the slash must not read as two different servers.
    """
    parts = urlparse(endpoint_url)
    return parts._replace(scheme=parts.scheme.lower(), netloc=parts.netloc.lower(),
                          path=parts.path.rstrip('/')).geturl()


def load_submission_record(record_path: Path) -> Dict[str, Any]:
    """The campaign's record, or {} when there has never been one (a first submission).

    Raises:
        ValueError: if a record EXISTS but cannot be read as one. That file is the memory of
            what is already live on a server, so "unreadable" must not decay into "nothing
            was sent": a merge conflict (the record is git-tracked, and two machines are
            exactly the case it guards) or a truncated write are the usual causes.
    """
    if not record_path.exists():
        return {}
    try:
        with open(record_path, 'r', encoding='utf-8') as f:
            record = json.load(f)
        endpoints = record['endpoints']
        if not isinstance(endpoints, dict):
            raise ValueError("'endpoints' is not a per-endpoint mapping")
        for state in endpoints.values():
            int(state['submitted_lines'])
    except (json.JSONDecodeError, OSError, KeyError, TypeError, ValueError) as e:
        raise ValueError(
            f"{record_path.name} exists but is not a readable submission record ({e}). It says "
            f"what is already live on a server, so it can't be treated as 'nothing was sent'. "
            f"Repair it (a merge conflict, a truncated write, or a record from before the "
            f"per-endpoint format - `git show HEAD:{record_path.as_posix()}` recovers the "
            f"committed copy) or, for a case checked by hand, --ignore-submission-guard, "
            f"which starts a fresh record."
        )
    return record


def check_resume_state(record: Dict[str, Any], digest: str, submitted_lines: Set[int],
                       endpoint_url: str, min_confidence: float, input_file: Path,
                       record_path: Path, sidecar_path: Path, total_lines: int,
                       total_bytes: int, max_confidence: Optional[float] = None,
                       types: Optional[Dict[str, tuple]] = None) -> Optional[str]:
    """
    Refuse to submit when the resume sidecar no longer describes this file and this endpoint.

    The sidecar is a set of LINE NUMBERS and nothing else - it doesn't know which file they
    index or which server they went to - so three things silently turn it into a lie:
    editing or reordering the JSONL under it, losing it (deleted, or a second machine that
    never had it), and pointing the same file at a second server. The first two re-POST
    records that are already live and duplicate their labels - a 9,000-record city doubles
    itself without a single error being raised. The third does the opposite: the lines a
    staging run claimed are skipped on the production run and never reach the live city.
    The per-endpoint record written beside the sidecar is what makes all three visible.

    The one change that is not a lie is a pure APPEND (issue #59): a gap-fill adds panos to
    the end of the file, every recorded line keeps its number, and resuming is correct. That
    case is proven byte-for-byte by append_check and returned as a note to print; every
    other difference still refuses.

    A BAND campaign (max_confidence set, issue #20) is the one legitimate way to send a
    second threshold to a server, and only to one older than v11.19.0 (check_band_server,
    which process_jsonl_file asks first): it ships exactly the labels between the new threshold and
    the one the server holds. So it is allowed only on top of a complete campaign at
    exactly max_confidence, on the unchanged file, and it resumes from its own sidecar
    (see check_band_state).

    A MULTI-TYPE file (issue #168) passes `types` = {T: (that type's sidecar lines, its
    min_confidence, its sidecar path)}. The file-level checks (hash, append) are the same;
    then each type is held, against `endpoints[ep].types[T]`, to exactly the checks a
    single-type campaign gets against `endpoints[ep]` (_check_lines_state). A whole-line
    sidecar beside a multi-type file, a single-type file whose record has per-type entries,
    and a multi-type file whose record has none are refused: each means the file and the
    record describe different campaigns.

    Returns:
        A note to print when the file grew by a pure append, else None.

    Raises:
        ValueError: if the input file changed; if the sidecar accounts for fewer lines than
            the record says already went to this endpoint; if the sidecar holds lines that
            went to a different endpoint than the one being submitted to; or if this run's
            --min-confidence differs from the one this endpoint was submitted at.
    """
    if max_confidence is not None:
        check_band_state(record, digest, submitted_lines, endpoint_url, min_confidence,
                         max_confidence, input_file, record_path, sidecar_path, total_lines)
        return None
    if types is not None and submitted_lines:
        # Checked with or without a record: the sidecar alone says lines went out whole.
        raise ValueError(
            f"{sidecar_path.name} holds {len(submitted_lines)} line(s), but {input_file.name} "
            f"holds several label types, whose progress lives in one <file>.type-<T>.submitted "
            f"per type (issue #168). A whole-line sidecar beside it means it was sent as one "
            f"submission per line, every type under one label type; check what is live on "
            f"that server, then move the sidecar aside. --ignore-submission-guard overrides.")
    if not record:
        return None

    append_note = None
    recorded_digest = record.get('sha256')
    if recorded_digest and recorded_digest != digest:
        append_note, reason = append_check(record, input_file, total_lines, total_bytes)
        if append_note is None:
            raise ValueError(
                f"{input_file.name} has changed since the submission recorded in {record_path.name} "
                f"(sha256 {digest[:12]}... != {recorded_digest[:12]}...). {sidecar_path.name} holds "
                f"line numbers against the old file, so resuming would skip and re-send the wrong "
                f"records. A pure append - a gap-fill (issue #32) on an already-submitted run - "
                f"would resume instead, but this is not one: {reason} Restore the file that was "
                f"submitted, or start a new campaign under a new name. --ignore-submission-guard "
                f"overrides."
            )

    endpoint = canonical_endpoint(endpoint_url)
    states = record['endpoints']
    if types is None:
        if (states.get(endpoint) or {}).get('types'):
            raise ValueError(
                f"{record_path.name} records a per-type campaign to {endpoint} (issue #168), "
                f"but {input_file.name} now holds a single label type: it is not the file that "
                f"record describes. Restore that file, or start a new campaign under a new "
                f"name. --ignore-submission-guard overrides.")
        _check_lines_state(states, endpoint, submitted_lines, min_confidence, input_file,
                           record, record_path, sidecar_path, total_lines)
        return append_note

    # A multi-type file (issue #168): every type is a campaign of its own over the same line
    # numbers, with its own sidecar, so each is held to exactly the single-type checks.
    # Every endpoint, not only this one: a whole-line entry on a test server says this file
    # already went out somewhere with every type under one label type.
    whole = sorted(url for url, st in states.items()
                   if st.get('submitted_lines') and 'types' not in st)
    if whole:
        raise ValueError(
            f"{record_path.name} records line(s) of {input_file.name} sent to "
            f"{', '.join(whole)} WITHOUT per-type entries, but the file holds several label "
            f"types (issue #168). Code before #168 would have sent every type there under one "
            f"label type; check what is live on that server before going on. "
            f"--ignore-submission-guard overrides.")
    unclaimed = []
    for label_type, (lines, confidence, path) in sorted(types.items()):
        view = {url: (st.get('types') or {}).get(label_type) or {} for url, st in states.items()}
        try:
            _check_lines_state(view, endpoint, lines, confidence, input_file, record, record_path,
                               path, total_lines, f"types.{label_type}.submitted_lines")
        except UnclaimedLines as e:
            unclaimed.append(e)       # only once no type has another refusal
    if unclaimed:
        raise UnclaimedLines(" ALSO: ".join(map(str, unclaimed)),
                             {k: v for e in unclaimed for k, v in e.credit.items()})
    return append_note


def _check_lines_state(states: Dict[str, Any], endpoint: str, submitted_lines: Set[int],
                       min_confidence: float, input_file: Path, record: Dict[str, Any],
                       record_path: Path, sidecar_path: Path, total_lines: int,
                       field: str = 'submitted_lines') -> None:
    """check_resume_state's per-campaign checks: the sidecar at `sidecar_path` against
    `states`, a {endpoint: state} view of one campaign (the endpoint entries themselves for
    a single-type file; each endpoint's `types[T]` for type T of a multi-type one). `field` is
    where the endpoint's entry keeps this campaign's line count."""
    already = states.get(endpoint, {}).get('submitted_lines', 0)
    if already > len(submitted_lines):
        # Judged against the file as it is NOW, not as the record found it: a run that was
        # complete and has since been gap-filled has lines left to send, and saying otherwise
        # would either lose them or push the user to an override that re-POSTs the lot.
        recorded_lines = record.get('total_lines')
        recorded_lines = recorded_lines if isinstance(recorded_lines, int) else None
        covered = recorded_lines is not None and already >= recorded_lines
        grown = total_lines - recorded_lines if recorded_lines is not None else 0
        lost = ("The resume sidecar is missing, truncated, or from a different machine - "
                "submitting now would re-POST records that are already live and duplicate "
                "their labels. Restore the sidecar first (a backup copy). ")
        if grown > 0 and covered:
            detail = (f"That campaign covered the whole file as recorded, but {input_file.name} "
                      f"has since grown by {grown} line(s), and without the sidecar there is no "
                      f"way to tell which lines those are - the {already} already-submitted ones "
                      f"cannot be skipped. Restore the sidecar (a backup copy); it is the only "
                      f"thing that separates the new lines from the live ones. ")
        elif grown > 0:
            detail = (lost + f"{input_file.name} has also grown by {grown} line(s) since that "
                      f"record, so the sidecar is the only thing that tells the new lines from "
                      f"the live ones. ")
        elif covered:
            detail = "That campaign ran to completion, so there is nothing left to send there. "
        else:
            detail = lost
        raise ValueError(
            f"{record_path.name} says {already} line(s) of {input_file.name} were already "
            f"submitted to {endpoint}, but {sidecar_path.name} accounts for only "
            f"{len(submitted_lines)}. " + detail + "--ignore-submission-guard overrides."
        )

    recorded_confidence = states.get(endpoint, {}).get('min_confidence')
    if recorded_confidence is not None and recorded_confidence != min_confidence:
        # The band route only exists DOWNWARD: a band adds the labels between a lower
        # threshold and the one the server holds. When this run's threshold is ABOVE the
        # recorded one the server already has these labels and more, so naming a band would
        # print an impossible `--min-confidence 0.55 --max-confidence 0.3` (a band is
        # [min, max)). Say what is actually true instead.
        if min_confidence < recorded_confidence:
            route = (f"to ADD the labels a lower threshold finds, send them as a band: "
                     f"--min-confidence {min_confidence} --max-confidence {recorded_confidence}, "
                     f"which only a server older than v11.19.0 accepts "
                     f"(--allow-band-old-server).")
        else:
            route = (f"This run's threshold is HIGHER, so {endpoint} already holds every label "
                     f"it would send - there is nothing to add, and no band goes upward.")
        raise ValueError(
            f"{record_path.name} says {endpoint} holds labels down to --min-confidence "
            f"{recorded_confidence}, but this run uses {min_confidence}. One server should hold "
            f"one threshold's labels, and the record can only count at one. Use "
            f"--min-confidence {recorded_confidence}; {route} --ignore-submission-guard overrides."
        )

    # More sidecar lines than this endpoint is recorded to have, while another endpoint has
    # a count: those extra lines went there, or a run here was killed before it wrote the
    # record. (`already` is 0 for an endpoint the record has never seen.) Last, because the
    # override of this one is an answer (UnclaimedLines), not a bypass of another refusal.
    elsewhere = sorted(url for url, state in states.items()
                       if url != endpoint and state.get('submitted_lines'))
    if len(submitted_lines) > already and elsewhere:
        raise unclaimed_lines(sidecar_path, record_path, len(submitted_lines), already, endpoint,
                              elsewhere, field)


def check_band_server(min_confidence: float, max_confidence: float) -> None:
    """Refuse a band before its first POST: current servers cannot take one.

    Since v11.19.0 PS answers 409 for a pano that already holds live AI labels of the type,
    which is every pano the base campaign labeled. A band would insert only on the panos
    without any, then stop at the first 409, and could never complete. The sender cannot see
    the server's version, so --allow-band-old-server is the operator's word that it is older.

    Raises:
        ValueError: always; process_jsonl_file downgrades it under the override.
    """
    raise ValueError(
        f"a band ({band_key(min_confidence, max_confidence)}, --max-confidence) adds labels to "
        f"panos that already hold some, and since v11.19.0 Project Sidewalk answers 409 for "
        f"any pano that already holds live AI labels of the type (SidewalkWebpage#5382). It "
        f"would insert labels only on the panos that have none yet and could never complete. "
        f"If you have confirmed that this server is older than v11.19.0, pass "
        f"--allow-band-old-server (recorded in the submission record).")


def check_band_state(record: Dict[str, Any], digest: str, band_lines: Set[int],
                     endpoint_url: str, min_confidence: float, max_confidence: float,
                     input_file: Path, record_path: Path, sidecar_path: Path,
                     total_lines: int) -> None:
    """Refuse a band campaign that would not be exactly "the labels this server lacks".

    The band [min, max) is only new to the server if the server holds everything at or above
    max and nothing below it, and only indexes the right records if the file is the one the
    base campaign was recorded against. The band's own sidecar is endpoint-agnostic like the
    base one, so the same two lies apply to it (lost, or carried over from another server)
    and are caught the same way from the per-endpoint band entry in the record.
    """
    if not min_confidence < max_confidence:
        raise ValueError(f"--min-confidence {min_confidence} must be below --max-confidence "
                         f"{max_confidence}: a band is [min, max).")
    endpoint = canonical_endpoint(endpoint_url)
    state = (record.get('endpoints') or {}).get(endpoint) if record else None
    if not state:
        raise ValueError(
            f"{record_path.name} records no campaign to {endpoint}, so there is nothing for a "
            f"band [{min_confidence}, {max_confidence}) to sit on top of. Submit the file "
            f"normally (--min-confidence {min_confidence}, no --max-confidence) instead."
        )
    if record.get('sha256') != digest:
        raise ValueError(
            f"{input_file.name} is not the file {record_path.name} was recorded against "
            f"(sha256 {digest[:12]}... != {str(record.get('sha256'))[:12]}...). A band re-reads "
            f"the recorded lines, so it needs that exact file; if the file was gap-filled, "
            f"submit the appended lines normally first."
        )
    recorded_lines = record.get('total_lines')
    if state.get('submitted_lines', 0) < (recorded_lines if isinstance(recorded_lines, int)
                                          else total_lines):
        raise ValueError(
            f"{endpoint} holds {state.get('submitted_lines', 0)} of {recorded_lines} lines of "
            f"{input_file.name}; a band only makes sense on top of a COMPLETE campaign. Finish "
            f"the base campaign first."
        )
    key = band_key(min_confidence, max_confidence)
    bands = state.get('bands') or {}
    held = state.get('min_confidence')
    if held is None:
        # A record written before `min_confidence` was tracked. There is no way to tell what
        # tier the server holds, and guessing either way risks a re-send or a gap.
        raise ValueError(
            f"{record_path.name} records a campaign to {endpoint} but no --min-confidence, so "
            f"it predates threshold tracking and cannot say what tier that server holds. A band "
            f"is only safe on top of a known tier. Establish it by hand: confirm what was "
            f"submitted, add \"min_confidence\": <tier> to that endpoint's entry in "
            f"{record_path.name}, then re-run. (--ignore-submission-guard overrides, but it "
            f"also silences the lost- and foreign-sidecar checks.)"
        )
    already = (bands.get(key) or {}).get('submitted_lines', 0)
    # A band that already completed moved the endpoint's threshold down to its floor, so a
    # re-run of that same band is an idempotent resume (nothing left to send), not a gap.
    # "Completed" must be judged against the file as it is NOW, not just from the record:
    # a gap-fill (issue #32) appends panos AFTER a band completes, the base campaign ships
    # them at the band's floor via the append path, and an accidental re-run of the band
    # command would then find a sidecar that never saw those line numbers and POST their
    # [min, max) labels a second time. PS is insert-only, so that is permanent.
    band_complete = key in bands and already >= total_lines
    if held != max_confidence and not (band_complete and held == min_confidence):
        if key in bands and held == min_confidence:
            raise ValueError(
                f"the {key} band to {endpoint} completed over {already} line(s), but "
                f"{input_file.name} now holds {total_lines}. Those {total_lines - already} new "
                f"line(s) are a gap-fill, and they belong to the BASE campaign at the tier the "
                f"server now holds - re-running the band would re-send the band labels of every "
                f"line the current sidecar is missing. Submit them normally instead: "
                f"--min-confidence {min_confidence} (no --max-confidence)."
            )
        raise ValueError(
            f"{endpoint} holds labels down to --min-confidence {held}, so the band that adds "
            f"the next tier is --max-confidence {held}, not {max_confidence}: anything else "
            f"would re-send labels the server has (PS is insert-only) or leave a gap."
        )
    # A file with nothing stored in [min, max) would run to "completion" without a single
    # POST - every line marked done as an empty band - and the completion branch would then
    # drop the endpoint's recorded threshold to `min_confidence`, so the record would claim
    # the server holds a tier it has never been sent. Runs from before the storage floor
    # (#28) are exactly this shape: `results.jsonl` holds nothing below 0.55, so the obvious
    # first command on such a city is the one that corrupts its record.
    if count_band_labels_in_file(input_file, min_confidence, max_confidence) == 0:
        floor = _storage_floor_for(input_file)
        stored = count_band_labels_in_file(input_file, min_confidence, max_confidence,
                                           mask_rig=False)
        if stored:
            # It holds a band; every label in it is on the camera rig. Re-inferring would
            # produce the same rig detections, so that advice would send the operator in a
            # circle - the band simply does not exist for this file.
            why = (f" It does hold {stored} detection(s) in that range, but every one of them "
                   f"is on the camera vehicle (see detectors.on_camera_rig) and is never "
                   f"submitted.")
            advice = "There is no band to ship here."
        else:
            why = ("" if floor is None or floor < max_confidence else
                   f" {input_file.name} comes from a run whose detection_storage_floor is "
                   f"{floor}, at or above --max-confidence {max_confidence}, so it can never "
                   f"hold one.")
            advice = ("Re-infer the run's panos at the current storage floor first "
                      "(scripts/reinfer.py) and ship the band from the file that produces.")
        raise ValueError(
            f"{input_file.name} holds no labels at all in [{min_confidence}, {max_confidence}), "
            f"so this band would mark every line done without sending anything and then record "
            f"{endpoint} as holding labels down to {min_confidence} - which it would not.{why} "
            f"{advice}"
        )
    if already > len(band_lines):
        if band_complete:
            # Nothing is left to send, so the missing sidecar cannot cause a re-send: the
            # record accounts for every line itself. Refusing here would push the user to
            # --ignore-submission-guard, which silences the checks that DO still matter -
            # and which, with an empty sidecar, would then re-POST the whole band. So this
            # is a hard stop, not a warning: CampaignComplete is NOT a ValueError and is
            # never downgraded by the override.
            raise CampaignComplete(
                f"the {key} band to {endpoint} is already complete over all {total_lines} "
                f"line(s) per {record_path.name}; {sidecar_path.name} accounts for only "
                f"{len(band_lines)}, so it was lost or truncated. Nothing is left to send. "
                f"Restore the sidecar if you want a resumable record of it."
            )
        raise ValueError(
            f"{record_path.name} says {already} line(s) of the {key} band already went to "
            f"{endpoint}, but {sidecar_path.name} accounts for only {len(band_lines)}. The band "
            f"sidecar is missing or truncated; submitting now would re-send band labels that "
            f"are already live. Restore it first. --ignore-submission-guard overrides."
        )
    elsewhere = sorted(url for url, st in (record.get('endpoints') or {}).items()
                       if url != endpoint and ((st.get('bands') or {}).get(key) or {})
                       .get('submitted_lines'))
    if len(band_lines) > already and elsewhere:
        raise unclaimed_lines(sidecar_path, record_path, len(band_lines), already, endpoint,
                              elsewhere, f"bands.{key}.submitted_lines", f"of the {key} band ")


def _gate_text(gate: Optional[float]) -> str:
    """A range-gate cut as the messages print it."""
    return "none (ungated)" if gate is None else f"{gate:g} deg below the horizon"


def range_gate_on_resume(entry: Dict[str, Any], label_type: str, input_file: Path,
                         lines: Set[int], min_confidence: float,
                         max_confidence: Optional[float], campaign: str, endpoint: str,
                         record_path: Path, trusted: bool = True) -> tuple:
    """(the range-gate cut this run sends a campaign under, a note to print or None), issue #192.

    `entry` is the campaign's entry in the record for this endpoint (the endpoint entry, a
    band, or `types[T]`; {} when there is none), `lines` the lines its sidecar says were sent.
    A campaign with no entry takes the spec's gate (DetectorSpec.min_depression_deg). One with
    an entry was sent under the gate the entry records (`range_gate_deg`; absent = None =
    ungated, as every entry written before #192 was). When that equals the spec's there is
    nothing to decide.

    When it differs, changing it mid-campaign would put part of the campaign under each rule,
    and the record can recount only one. Gating only REMOVES labels, so if the lines already
    sent carry the same number of labels under either cut, no sent label is affected: the run
    ADOPTS the spec's gate, the record will say so, and a note is returned. (Juneau's first
    Crosswalk test campaign, 8 lines and 0 labels, sent before the gate existed, is this case.)

    That proof is only as good as its evidence, so adoption needs all of:
      - `trusted`: the resume guard passed WITHOUT --ignore-submission-guard. After an
        override the sidecar or the threshold may not describe what was sent (a lost sidecar
        reads as "0 lines sent"), so the recorded cut is kept, with a note;
      - a sidecar that accounts for every line the entry records as sent (else the same);
      - counts taken at the entry's RECORDED min_confidence (this run's when it has none, as
        a band entry does, whose key fixes its range), never at a changed --min-confidence.

    Raises:
        ValueError: when a sent line carries a label one cut keeps and the other drops.
            --ignore-submission-guard downgrades it; the caller then sends the rest under the
            RECORDED cut, so the campaign stays one rule and its record stays exact.
    """
    gate = spec_for(label_type).min_depression_deg
    if not entry:
        return gate, None
    recorded = entry.get('range_gate_deg')
    if recorded == gate:
        return gate, None
    recorded_lines = int(entry.get('submitted_lines') or 0)
    if not trusted or recorded_lines > len(lines):
        why = ("the resume guard was overridden" if not trusted else
               f"{len(lines)} sidecar line(s) do not account for the {recorded_lines} recorded")
        return recorded, (f"the {campaign} campaign to {endpoint} keeps its recorded range gate, "
                          f"{_gate_text(recorded)}, not the spec's {_gate_text(gate)}: {why}, so "
                          f"whether a sent label is affected cannot be proven (issue #192).")
    masked = bool(entry.get('rig_masked', False))
    at = entry.get('min_confidence')
    at = min_confidence if at is None else at

    def count(cut):
        return count_labels(input_file, lines, at, max_confidence, mask_rig=masked,
                            label_type=label_type, range_gate=cut)
    before, after = count(recorded), count(gate)
    if before == after:
        return gate, (f"the {campaign} campaign to {endpoint} was recorded with range gate "
                      f"{_gate_text(recorded)}; its {len(lines)} sent line(s) carry {before} "
                      f"label(s) under that gate and under this run's, so no sent label is "
                      f"affected. It adopts this run's gate, {_gate_text(gate)} (issue #192), "
                      f"and {record_path.name} records it.")
    raise ValueError(
        f"{record_path.name} says the {campaign} campaign to {endpoint} was sent with range gate "
        f"{_gate_text(recorded)}, but this run applies {_gate_text(gate)} (issue #192). The "
        f"{len(lines)} line(s) already sent carry {before} label(s) under the recorded gate and "
        f"{after} under this run's, so changing it now would leave the campaign under two rules "
        f"and its record unable to count what is live. --ignore-submission-guard finishes the "
        f"campaign under the recorded gate ({_gate_text(recorded)}). The labels a gate holds "
        f"back stay in {input_file.name}, but no route sends them later yet: that needs new "
        f"code (e.g. a gate band, by analogy with confidence bands).")


def first_pano_source(input_file: Path) -> Optional[str]:
    """`pano.source` of the first record - a results file is single-source, so that is the
    file's source. None for an empty or malformed head."""
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    return (json.loads(line).get('pano') or {}).get('source')
                except (ValueError, AttributeError):
                    return None
    return None


STORE_SOURCE_DETAIL = 'ps_store'   # scripts/detect_from_store.SOURCE_DETAIL


def check_store_built(input_file: Path) -> Optional[str]:
    """Refuse (ValueError) a file rebuilt from the Project Sidewalk pano store, unless none of
    its label types is one the store-built run already put live.

    scripts/detect_from_store.py (issue #56) rebuilds a city's run from the pixels PS
    already holds, to evaluate the labels that city already has; by construction its
    >= 0.55 detections ARE the live AI labels. Sending it would insert every one of them a
    second time, and PS is insert-only for AI labels (SidewalkWebpage#5382), so nothing
    could retire the copies. A fresh file has no submission record, so check_resume_state
    cannot see it: this is that guard. A record is store-built when its pano block says
    `source_detail: "ps_store"`, or when the run's manifest beside the file carries a
    `pixels` block. Overridden only with --allow-store-file.

    Type-aware (#168/#169): the store's live AI labels are all CurbRamp, so the refusal
    applies only when CurbRamp is among the file's label types (file_label_types, so a
    pre-#168 untyped line reads as CurbRamp). A store-built file of other types only (e.g.
    NoCurbRamp) duplicates no AI label and passes; the return value then says why, for the
    caller to print and record. Returns None for a file that is not store-built.
    """
    reason = None
    manifest_path = input_file.parent / 'manifest.json'
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        except ValueError:
            manifest = {}
        if isinstance(manifest, dict) and manifest.get('pixels') is not None:
            reason = (f"{manifest_path} carries a `pixels` block: this run was rebuilt from the "
                      f"pano store (scripts/detect_from_store.py)")
    if reason is None:
        n = 0
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                if STORE_SOURCE_DETAIL in line and line.strip():
                    try:
                        pano = json.loads(line).get('pano') or {}
                    except ValueError:
                        continue
                    n += pano.get('source_detail') == STORE_SOURCE_DETAIL
        if n:
            reason = (f"{n} record(s) in {input_file.name} have source_detail "
                      f"\"{STORE_SOURCE_DETAIL}\": they were rebuilt from the pano store "
                      f"(scripts/detect_from_store.py)")
    if reason is None:
        return None
    types = file_label_types(input_file)
    if CURB_RAMP in map(ps_label_type, types):
        raise ValueError(
            f"{reason}, and the file carries {CURB_RAMP} labels, which are the ones already "
            f"live. Sending them would duplicate them. (--allow-store-file overrides)")
    return (f"{reason}, but it carries only {', '.join(types)} labels; the store's live AI "
            f"labels are all {CURB_RAMP}, so none is duplicated (type-aware store guard, #169).")


def decode_record_value(counts) -> Any:
    """What a submission record stores under `detection_decode` (#111): the decode's name
    when the file holds one decode, else the full mix as {decode: records}, so a campaign
    sent under --allow-mixed-decode can never read back as argmax.

        >>> from collections import Counter
        >>> decode_record_value(Counter({'argmax': 2, 'gaussian': 1}))
        {'argmax': 2, 'gaussian': 1}
        >>> decode_record_value(Counter({'gaussian': 3})), decode_record_value(Counter())
        ('gaussian', 'argmax')
    """
    if len(counts) > 1:
        return dict(sorted(counts.items()))
    return next(iter(counts)) if counts else DECODE_ARGMAX


def type_frame_counts(input_file: Path) -> Dict[str, tuple]:
    """{label_type: (Counter of decodes, Counter of border rules)} over every parseable line
    of a results file, per type that ran on the line (registry.type_markers: CurbRamp's are
    the line-level markers, every other type's ride in models[T]). For a CurbRamp-only file
    the two Counters are decodes_in_file's and borders_in_file's. A file with no parseable
    line reads as CurbRamp with empty Counters (argmax / exclude).

    A line that is not a JSON object is skipped (the send loop reports it). A line whose
    ``models`` map lacks a type its ``label_types`` lists RAISES ValueError: main.py never
    writes one, and skipping it would also hide the frames of the line's other types, which
    the send loop can still send."""
    from collections import Counter
    out: Dict[str, tuple] = {}
    with open(input_file, 'r', encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                markers = [(t, type_markers(record, t)) for t in record_types(record)]
            except KeyError as e:
                raise ValueError(
                    f"{input_file.name} line {n}: its models map has no entry for {e}, a type "
                    f"its label_types lists; the record is inconsistent, so its frame cannot be "
                    f"checked") from None
            except (ValueError, AttributeError, TypeError):
                continue
            for t, (decode, border) in markers:
                decodes, borders = out.setdefault(t, (Counter(), Counter()))
                decodes[decode] += 1
                borders[border] += 1
    return out or {CURB_RAMP: (Counter(), Counter())}


def record_label_types(record: Dict[str, Any]) -> list:
    """The label types a submission record's campaign sent: its `label_types` (written for
    every file that is not CurbRamp-only), else the union of its per-type endpoint entries,
    else ['CurbRamp'] (every record of a CurbRamp-only file, before and since #168)."""
    if record.get('label_types'):
        return sorted(record['label_types'])
    types = {t for state in (record.get('endpoints') or {}).values() if isinstance(state, dict)
             for t in (state.get('types') or {})}
    return sorted(types) or [CURB_RAMP]


def _recorded_frame_value(record: Dict[str, Any], key: str, default: str,
                          label_type: str) -> Any:
    """A submission record's `key` (detection_decode / detection_border) for one type: the
    top-level key for CurbRamp, `type_frames[T][key]` for any other type."""
    if label_type == CURB_RAMP:
        return record.get(key, default)
    return ((record.get('type_frames') or {}).get(label_type) or {}).get(key, default)


def recorded_decode(record: Dict[str, Any], label_type: str = CURB_RAMP) -> str:
    """The decode a submission record says its ``label_type`` labels went out under, as one
    string: `detection_decode` when it names one, 'mixed' when it holds a mix or the campaign
    was sent under --allow-mixed-decode, and 'argmax' when the key is absent (every record
    written before #111, and every argmax campaign since). CurbRamp's is the top-level key;
    another type's is in `type_frames[T]` (write_submission_record).

    The override marker is record-wide, not per type: on a record of a multi-type campaign
    sent under --allow-mixed-decode, EVERY type reads 'mixed', including a type the override
    was not about, so a later campaign of that type beside it is refused too. That errs on
    the refusing side, and the override names the reason."""
    value = _recorded_frame_value(record, 'detection_decode', DECODE_ARGMAX, label_type)
    if isinstance(value, dict) or record.get('mixed_decode_override'):
        return 'mixed'
    return value


def campaign_records(input_file: Path, endpoint_url: Optional[str] = None) -> Dict[str, Any]:
    """Every OTHER campaign the frame guards (decode #111, border #130) compare a file with,
    as {name: record}: each `*.submission.json` beside the file, plus -- when the endpoint is
    known -- each `*.submission.json` in a SIBLING run directory (`runs/*/`) that records a
    campaign on the same endpoint.

    The sibling scan is what makes the guards per CITY rather than per directory, with one
    assumption: it keys on the ENDPOINT, not on the city's area. In production one PS server
    is one city (its own host), so they coincide; a shared host -- a dev or localhost server
    that several cities are tested against -- would make one city's campaign block another's
    (override with the --allow-mixed-* flag). A sibling record that cannot be read is skipped
    with a warning on stderr. One PS server is one city, and the documented way to re-run a live city under a new rule is a
    new `--name`, i.e. a new `runs/<name>/` directory, so a directory-only guard never sees
    the campaigns it exists to protect (#131 review S1: a keep file in runs/laurens_keep/ went
    out beside the live exclude campaign in runs/laurens/ with no override). Names of
    sibling records are `<dir>/<file>`. Siblings are scanned only when the file sits in a
    `runs/<name>/` directory, the layout main.py writes, on any path it is reached by
    (curb_ramp_model_guard.paths_to: relative, `Runs/`, through symlinks). A record written
    outside a runs tree is still invisible, as it is to check_live_positions, and so are the
    siblings of a file named by a real path that has no runs/ folder in it.

    Example::

        >>> campaign_records(Path('runs/laurens_keep/results.jsonl'),
        ...                  'https://sidewalk-laurens.cs.washington.edu/ai/submitLabelsOnPano')
        ... # doctest: +SKIP
        {'laurens/results.jsonl.submission.json': {...}}
    """
    reached = curb_ramp_model_guard.paths_to(input_file)    # before abspath: it uses $PWD too
    input_file = Path(os.path.abspath(input_file))
    own = submission_record_path(str(input_file))
    out = {}

    def read(record_path):
        try:
            record = json.loads(record_path.read_text(encoding='utf-8'))
        except (ValueError, OSError) as e:
            # Skipped, not fatal: this file's OWN record is refused by load_submission_record
            # when unreadable, but a neighbour's corrupt record must not block every other
            # campaign in the city. Said out loud, because a skipped record is a campaign the
            # guard cannot see.
            print(f"WARNING: frame guard skipped unreadable submission record {record_path} "
                  f"({e})", file=sys.stderr)
            return None
        return record if isinstance(record, dict) and record.get('endpoints') else None

    for record_path in sorted(input_file.parent.glob('*.submission.json')):
        if record_path != own and (record := read(record_path)) is not None:
            out[record_path.name] = record
    runs_dirs = {p.parent.parent for p in {input_file, *reached}
                 if p.parent.parent.name.casefold() == 'runs'}
    if endpoint_url is not None:
        endpoint = canonical_endpoint(endpoint_url)
        here = input_file.parent.resolve()
        # Once each, though symlinks can lead to one runs/ folder by two paths.
        found = {r.resolve(): r for d in sorted(runs_dirs) for r in d.glob('*/*.submission.json')}
        for record_path in sorted(found.values()):
            if record_path.parent.resolve() == here:
                continue
            record = read(record_path)
            if record is not None and endpoint in {canonical_endpoint(u)
                                                   for u in record['endpoints']}:
                name = f'{record_path.parent.name}/{record_path.name}'
                out[str(record_path) if name in out else name] = record     # two runs/ folders
    return out


def check_detection_decode(input_file: Path, endpoint_url: Optional[str] = None,
                           counts: Optional[Dict[str, tuple]] = None) -> str:
    """The file's peak decode (#111); ValueError when it mixes decodes, or when another
    campaign recorded in the same directory went out under a different one (or a mix).

    argmax and gaussian place the same peaks a fraction of a coarse heatmap cell apart
    (median 0.1-0.3 heatmap px per axis; a re-anchored peak can move about one cell,
    8.7 px measured), and PS places a label once, at insert. A file mixing the two would
    send part of a city in each frame; a gaussian campaign beside argmax campaigns that are
    already live is a frame change for the whole city -- the same kind of decision as
    `--reposition-live-city`, and deliberate. Every `*.submission.json` in the file's
    directory is read (recorded_decode): a record without `detection_decode` was sent before
    #111 and is argmax; a record holding a mix, or sent under --allow-mixed-decode, differs
    from every single-decode file. Overridden only with --allow-mixed-decode, which the
    submission record then shows.

    Which campaigns are compared (campaign_records): those beside this file, and -- given
    ``endpoint_url`` -- those in sibling run directories on the same endpoint, so a re-run of
    a live city under a new `--name` is caught (#130 / #131 review S1). Without the endpoint
    the guard is per directory, as it was before #130.

    Per label type (#168): each type's detections in the file are checked against the
    campaigns that sent THAT type (record_label_types), using that type's own markers, so a
    Crosswalk file and the city's CurbRamp campaigns never compare with each other. Returns
    the CurbRamp decode (the value the record's top-level key holds; argmax when the file has
    no CurbRamp); type_frame_record_values gives every other type's. ``counts``: the file's
    type_frame_counts, when the caller already has them (one parse of the file, not one per
    check); None reads the file.
    """
    campaigns = campaign_records(input_file, endpoint_url)
    result = DECODE_ARGMAX
    counts = type_frame_counts(input_file) if counts is None else counts
    for t, (decodes, _) in sorted(counts.items()):
        what = input_file.name if t == CURB_RAMP else f"{input_file.name} ({t} detections)"
        decode = single_decode(decodes, what)
        others = {name: recorded_decode(record, t) for name, record in campaigns.items()
                  if t in record_label_types(record)}
        differ = {name: d for name, d in others.items() if d != decode}
        if differ:
            named = ', '.join(f'{name} ({d})' for name, d in sorted(differ.items()))
            raise ValueError(
                f"{what} was detected with the '{decode}' peak decode, but campaigns "
                f"already recorded beside it went out under another: {named}. Their labels are "
                f"live in that frame, so this is a whole-city frame change (#111; "
                f"docs/heatmap-grid.md). (--allow-mixed-decode overrides)")
        if t == CURB_RAMP:
            result = decode
    return result


def border_record_value(counts) -> Any:
    """What a submission record stores under `detection_border` (#130): the rule's name when
    the file holds one rule, else the full mix as {rule: records} (decode_record_value's twin).

        >>> from collections import Counter
        >>> border_record_value(Counter({'exclude': 2, 'keep': 1}))
        {'exclude': 2, 'keep': 1}
        >>> border_record_value(Counter({'keep': 3})), border_record_value(Counter())
        ('keep', 'exclude')
    """
    if len(counts) > 1:
        return dict(sorted(counts.items()))
    return next(iter(counts)) if counts else BORDER_EXCLUDE


def recorded_border(record: Dict[str, Any], label_type: str = CURB_RAMP) -> str:
    """The border rule a submission record says its ``label_type`` labels were found under, as
    one string: `detection_border` when it names one, 'mixed' when it holds a mix or the
    campaign was sent under --allow-mixed-border, and 'exclude' when the key is absent (every
    record written before #130, and every exclude campaign since). CurbRamp's is the
    top-level key; another type's is in `type_frames[T]`. The --allow-mixed-border marker is
    record-wide, so every type of such a record reads 'mixed' (as recorded_decode)."""
    value = _recorded_frame_value(record, 'detection_border', BORDER_EXCLUDE, label_type)
    if isinstance(value, dict) or record.get('mixed_border_override'):
        return 'mixed'
    return value


def type_frame_record_values(input_file: Path,
                             counts: Optional[Dict[str, tuple]] = None
                             ) -> Dict[str, Dict[str, Any]]:
    """What a submission record stores under `type_frames` for every type in the file but
    CurbRamp: {T: {'detection_decode': ..., 'detection_border': ...}}, each value a name or the
    full mix (decode_record_value / border_record_value). Empty for a CurbRamp-only file, so
    its record gains no key. ``counts`` as in check_detection_decode."""
    counts = type_frame_counts(input_file) if counts is None else counts
    return {t: {'detection_decode': decode_record_value(decodes),
                'detection_border': border_record_value(borders)}
            for t, (decodes, borders) in sorted(counts.items())
            if t != CURB_RAMP}


def check_detection_border(input_file: Path, endpoint_url: Optional[str] = None,
                           counts: Optional[Dict[str, tuple]] = None) -> str:
    """The file's peak border rule (#130); ValueError when it mixes rules, or when another
    campaign recorded in the same directory went out under a different one (or a mix).

    `keep` stores the seam-band peaks (within 10 heatmap px of the 360-degree seam; on the
    model's exact x8 upsample that is coarse columns 0 and 127, 5.6 degrees) that `exclude`
    drops, and PS places a label once, at insert. A `keep`
    campaign beside `exclude` campaigns that are already live adds seam-band labels to a city
    whose other labels were never looked for there -- for a re-run of the same panos, often
    beside a live neighbouring view of the same ramp. That is a whole-city decision, made the
    same way as check_detection_decode's and over the same campaigns (campaign_records: this
    directory, plus sibling run directories on the same endpoint -- the documented re-run of
    a live city is a new `--name`, i.e. a sibling directory), overridden only with
    --allow-mixed-border, which the submission record then shows. `wrap` (keep plus NMS
    across the seam) is a rule of its own: it differs from both others in which seam-band
    labels exist, so it is refused beside either, by the same string comparison.

    Per label type, exactly as check_detection_decode: a Crosswalk file found under `keep`
    (its spec's rule) compares only with campaigns that sent Crosswalk, so it neither refuses
    nor is refused by the city's `exclude` CurbRamp campaigns. Returns the CurbRamp rule
    (`exclude` when the file has no CurbRamp). ``counts`` as in check_detection_decode.
    """
    campaigns = campaign_records(input_file, endpoint_url)
    result = BORDER_EXCLUDE
    counts = type_frame_counts(input_file) if counts is None else counts
    for t, (_, borders) in sorted(counts.items()):
        what = input_file.name if t == CURB_RAMP else f"{input_file.name} ({t} detections)"
        border = single_border(borders, what)
        others = {name: recorded_border(record, t) for name, record in campaigns.items()
                  if t in record_label_types(record)}
        differ = {name: b for name, b in others.items() if b != border}
        if differ:
            named = ', '.join(f'{name} ({b})' for name, b in sorted(differ.items()))
            raise ValueError(
                f"{what} was detected with the '{border}' peak border rule, but "
                f"campaigns already recorded beside it went out under another: {named}. Their "
                f"labels are live under another seam rule, which stores the seam band "
                f"differently, so this is a whole-city frame change (#130; "
                f"docs/seam-band-130.md). (--allow-mixed-border overrides)")
        if t == CURB_RAMP:
            result = border
    return result


def recorded_precision(record: Dict[str, Any]) -> str:
    """The precision a submission record's labels were detected at, all types alike: 'fp32'
    when absent, 'mixed' for a campaign sent under --allow-mixed-precision (as any mix is)."""
    if record.get('mixed_precision_override'):
        return 'mixed'
    return record.get(PRECISION_KEY, PRECISION_FP32)


def check_detection_precision(input_file: Path, endpoint_url: str, label_types,
                              own: Optional[Dict[str, Any]],
                              allow_mixed: bool = False) -> tuple:
    """(what the submission record stores as the file's precision, why a refusal was
    overridden or None). ValueError, unless ``allow_mixed``, when the file mixes precisions or
    a campaign that sent one of its ``label_types`` went out at another (docs/half-precision.md).

    The campaigns are check_detection_decode's (campaign_records) plus ``own``, this
    file's submission record, whatever server it names (it holds one precision for them all):
    the changed-file guard covers it only until --ignore-submission-guard."""
    counts = precisions_in_file(input_file)
    value = dict(sorted(counts.items())) if len(counts) > 1 else next(iter(counts), PRECISION_FP32)
    campaigns = campaign_records(input_file, endpoint_url)
    if own:
        campaigns[submission_record_path(str(input_file)).name] = own
    live = {name: recorded_precision(record) for name, record in campaigns.items()
            if set(label_types) & set(record_label_types(record))}
    differ = ', '.join(f'{name} ({p})' for name, p in sorted(live.items()) if p != value)
    if isinstance(value, dict):
        problem = f"{input_file.name} mixes detection precisions {value}"
    elif differ:
        problem = (f"{input_file.name} was detected at {value}, but campaigns already recorded "
                   f"for this city went out at another precision: {differ}")
    else:
        return value, None
    problem += (". The two differ in a few detections, and labels already live cannot be "
                "withdrawn (docs/half-precision.md)")
    if not allow_mixed:
        raise ValueError(f"{problem}. (--allow-mixed-precision overrides)")
    print(f"WARNING (--allow-mixed-precision): {problem}.")
    return value, problem


def check_model_provenance(input_file: Path) -> None:
    """Refuse (ValueError) a file holding any record whose model training date is null.

    main.py writes a null `model_training_date` only under --allow-unknown-model-revision:
    the loaded Hugging Face revision was not in detectors.KNOWN_REVISIONS, so nobody has
    said what those weights are (issue #39). PS needs the date (it parses MM-dd-yyyy into a
    NOT NULL column), so every such POST would 400 — but refusing the file here says why,
    once, before any line is sent, instead of one opaque error per record. The fix is a
    KNOWN_REVISIONS row and a re-run, not an override: PS rows are permanent.

    On a multi-type line every ``models[T]`` is checked as well, since each type is its own
    POST under its own model (issue #168); `unknown` then counts (line, type) entries.

    Every other provenance key passes through untouched — `model_repo` and
    `model_revision` are forwarded like the rest of the record and ignored by the server's
    path-based reader — and legacy records, which carry neither, submit unchanged.
    """
    unknown = 0
    revisions = set()
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    record = json.loads(line)
                except ValueError:
                    continue  # reported per line by the send loop, as before
                # Explicit null only: that is the one shape main.py writes for an unknown
                # revision. (A record lacking the key predates any of this.)
                if 'models' in record:
                    # A multi-type line (issue #168) POSTs each type under its own model, so
                    # every models[T] must be dated, not only the one mirrored at line level.
                    for label_type, model in sorted(record['models'].items()):
                        if 'model_training_date' in model and model['model_training_date'] is None:
                            unknown += 1
                            revisions.add(f"{model.get('model_revision')} ({label_type})")
                elif 'model_training_date' in record and record['model_training_date'] is None:
                    unknown += 1
                    revisions.add(str(record.get('model_revision')))
    if unknown:
        # Worded to stay true after the SHA gains a KNOWN_REVISIONS row: the records were
        # still written without a date, and only a fresh run can produce dated ones.
        named = ", ".join(sorted(revisions))
        raise ValueError(
            f"{unknown} record(s) in {input_file.name} have no model_training_date: they were "
            f"written without a training date (run made under --allow-unknown-model-revision) "
            f"from revision(s) {named}. Project Sidewalk rejects a record without the date. "
            f"Make sure each revision has a row (with its training date) in "
            f"detectors.KNOWN_REVISIONS, then re-run detection into a fresh --name.")


def check_missing_ramps_placed(input_file: Path) -> None:
    """Refuse (ValueError) a file with a NoCurbRamp label that was not placed on the curb (#169).

    scripts/nocurbramp_place.py gives every label it places a `placement` block. A label without
    one sits where a map says the corner is (corner_labels.py export --unplaced, a file to look at),
    and a label at the wrong spot cannot be taken back. No flag overrides this.
    """
    unplaced = 0
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                unplaced += sum(not d.get('placement')
                                for d in sent_corners.missing_ramps(json.loads(line)))
            except (ValueError, AttributeError, KeyError, TypeError):
                continue  # reported per line by the send loop
    if unplaced:
        raise ValueError(
            f"{input_file.name} holds {unplaced} missing-ramp label(s) that were not placed on the "
            f"curb (no `placement`), so they sit at the map's point. Run "
            f"scripts/nocurbramp_place.py and export proposals.placed.jsonl; no flag overrides this.")


def check_position_state(input_file: Path, digest: str) -> Optional[Dict[str, Any]]:
    """Refuse (ValueError) to submit a Mapillary file whose pano-position check is missing,
    stale or flagged; return the check otherwise (None for a non-Mapillary file).

    SidewalkWebpage#5361: Mapillary SfM sequences can sit 8-10 m off the street as a block
    and every label inherits it 1:1. main.py ends every run with the check and writes
    position_check.json beside results.jsonl (or <stem>.position_check.json beside a
    scripts/reposition.py output); this is the fail-closed half - the only way to ship an
    unchecked or flagged file is --ignore-position-check. Only Mapillary carries two
    positions to choose between, so other sources are not gated. Staleness is the
    results file's sha256 against the one the check recorded, so a check cannot vouch for
    a file edited after it ran - and the check's `rule` and recorded knobs (threshold_m,
    resolution_floor_m, max_iqr_ratio, min_sequence) against position_check.RULE and its
    constants (position_check.rule_mismatches), so neither a verdict from a retired rule
    (the pre-#62 signed bias) nor one written with `--threshold 100` can vouch for it.
    """
    if first_pano_source(input_file) != 'mapillary':
        return None
    check, reason = position_check.load_check(input_file)
    run_dir = input_file.parent
    base = f"python scripts/position_check.py {run_dir.as_posix()}"
    rerun = base if input_file.name == 'results.jsonl' else f"{base} --results {input_file.as_posix()}"
    if check is None:
        raise ValueError(f"{reason}. Run: {rerun}  (--ignore-position-check overrides)")
    recorded = check.get('results_sha256')
    if recorded != digest:
        raise ValueError(
            f"{position_check.check_path_for(input_file).name} describes a different version of "
            f"{input_file.name} (sha256 {digest[:12]}... != {str(recorded)[:12]}...): the file changed "
            f"after the check ran, or the check predates results_sha256. Re-run: {rerun}  "
            f"(--ignore-position-check overrides)")
    mismatches = position_check.rule_mismatches(check)
    if mismatches:
        raise ValueError(
            f"{position_check.check_path_for(input_file).name} is stale: it was written with "
            f"{'; '.join(mismatches)}, so its flags do not mean what the gate needs them to "
            f"(a moved --threshold or --min-sequence can hide a drifted sequence). Re-run with "
            f"the defaults: {rerun}  (--ignore-position-check overrides)")
    flagged = check.get('flagged_sequences') or []
    if flagged:
        raise ValueError(
            f"{len(flagged)} sequence(s) in {input_file.name} sit grossly off the street on the "
            f"submitted position and the other Mapillary field fixes it ({position_check.check_path_for(input_file).name}). "
            f"Run: python scripts/reposition.py {input_file.as_posix()} --from-check, check the output "
            f"with {base} --results <output>, and submit that file instead  "
            f"(--ignore-position-check overrides)")
    return check


def check_live_positions(input_file: Path, endpoint_url: str, trust_own_record: bool = True) -> None:
    """Refuse (ValueError) to submit a file that would MOVE panos already carrying live
    labels on this endpoint - the frame-consistency guard of issue #62.

    PS computes a label's lat/lng ONCE, at insert, from the pano position in the payload
    (ExploreService.submitAiLabelData -> PanoDataService.toLatLng); resubmitting a pano
    upserts its pano row but never recomputes a label already stored. So resubmitting a
    pano at a new position leaves every label already live on it where it was - including
    labels a validator has already judged - and inserts a second copy of each at the new
    position (PS is insert-only for AI labels). Doing it right means retiring (soft-deleting)
    the live labels in the database first. A repositioned file (scripts/reposition.py) is a
    new file with a new hash, so the resume guard sees a fresh campaign and says nothing;
    this is what notices that its panos are the same panos a campaign already put on this
    server, at other coordinates. Moving them is a decision about the whole city, never
    about the file being submitted, so it is refused here and made on purpose with
    --reposition-live-city.

    Where a pano is live is decided by NEWEST CAMPAIGN WINS, PER PANO
    (position_check.live_positions): of every campaign recorded in this directory for this
    endpoint - sibling `*.submission.json` records and this file's own alike, bands
    included, each over the lines its sidecar says it sent - the one with the latest
    `last_submission_utc` that sent the pano holds its live position. That is what makes a
    partial reposition expressible: after Richmond's three drifted sequences were
    soft-deleted and resent at raw GPS (results.posfix3seq.raw.jsonl), the older
    results.jsonl / results.band.jsonl records still list those panos at SfM, and without
    the rule no file could pass. It also means this file's own campaign earns no exemption:
    a newer campaign that moved some of its panos refuses it (e.g. a later band sent from
    results.band.jsonl would put those 72 panos back at SfM), and so does resuming this
    file after a newer campaign moved panos it has not sent yet.

    A record whose file is missing, a partial campaign without its sidecar, or two
    campaigns recorded at the same instant that disagree on a pano refuse too: "cannot
    compare" must not read as "nothing moves". Campaigns submitted from another directory,
    or whose records were never committed, are invisible to this check.

    `trust_own_record=False` (process_jsonl_file passes it once --ignore-submission-guard
    has overridden the resume guard) leaves this file's own record out: it is then
    unreadable, or out of step with a lost sidecar, and that is the resume guard's to
    judge. Leaving a campaign out can only turn a pass into a refusal - the file itself
    always matches its own campaign - never the reverse.
    """
    endpoint = canonical_endpoint(endpoint_url)
    exclude = () if trust_own_record else (submission_record_path(str(input_file)).name,)
    live, problems = position_check.live_positions(input_file.parent, endpoint, exclude)
    if live:
        moved = position_check.moved_against_live(
            position_check.pano_positions_by_id(input_file), live)
        for campaign, pids in sorted(moved.items()):
            entry = live[pids[0]]
            problems.append(
                f"{len(pids)} pano(s) sit at other coordinates than in {campaign}, the newest "
                f"campaign here to send them (last sent {entry['at'] or 'at an unrecorded time'}; "
                f"{entry['lines']} line(s), {entry['labels']} label(s))")
    if problems:
        raise ValueError(
            f"{input_file.name} would move panos that already carry live labels on {endpoint}: "
            + "; ".join(problems) + ". PS places a label once, at insert, so resending those "
            f"panos at other coordinates duplicates the live labels on them unless they are "
            f"retired (soft-deleted) in the database first. Repositioning a city that has "
            f"shipped is a whole-city decision (issue #62), not a property of this file. "
            f"--reposition-live-city overrides, once that decision is made.")


def count_labels(input_file: Path, line_numbers: Set[int], min_confidence: float,
                 max_confidence: Optional[float] = None, mask_rig: bool = True,
                 label_type: Optional[str] = None, range_gate: RangeGate = True,
                 send_gate: Optional['crosswalk_gate.SendGate'] = None) -> int:
    """How many labels the given lines of the JSONL submit at `min_confidence`.

    Recounted from the file and the sidecar rather than accumulated in memory, so the record
    stays right across interrupted runs, resumed runs, and lines sent before the record existed.

    `mask_rig` must match how the campaign being counted actually shipped, NOT how this run
    would ship: a campaign that predates the nadir mask put rig labels on the server, and a
    recount that hides them understates what is live. Callers read it from the record's
    `rig_masked` (absent = a pre-mask campaign); see ``write_submission_record``.

    `label_type` counts one type's labels of a multi-type file (issue #168; see
    ``transform_record``); None is the single-type count it always was.

    `range_gate` is held to the same rule as `mask_rig` (issue #192): a recount passes the
    record's `range_gate_deg` (absent = None = a campaign sent ungated), never this run's.

    `send_gate` replays the Crosswalk gate the campaign was sent under (None = ungated); the
    resume guard (check_send_gate_on_resume) makes sure it is the recorded rule.
    """
    if not line_numbers:
        return 0
    labels = 0
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_number, line in enumerate(f, 1):
            if line_number in line_numbers and line.strip():
                labels += len(transform_record(json.loads(line), min_confidence,
                                               max_confidence, mask_rig, label_type,
                                               range_gate, send_gate)['labels'])
    return labels


def _storage_floor_for(input_file: Path) -> Optional[float]:
    """The run's recorded ``detection_storage_floor``, or None if it cannot be read.

    Only ever used to explain a refusal, never to make one, so every failure to read it
    (no manifest, a submission artifact sitting outside a run dir, unreadable JSON) is a
    silent None rather than an error.
    """
    try:
        manifest = json.loads((input_file.parent / 'manifest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    floor = manifest.get('detection_storage_floor')
    return floor if isinstance(floor, (int, float)) else None


def count_band_labels_in_file(input_file: Path, min_confidence: float,
                              max_confidence: Optional[float],
                              mask_rig: bool = True,
                              label_type: Optional[str] = None,
                              range_gate: RangeGate = True) -> int:
    """How many labels the WHOLE file holds in [min_confidence, max_confidence).

    Separate from ``count_labels`` because that one answers "what did these sidecar lines
    send?" and this one answers "is there anything here to send at all?" — the question a
    band has to settle before it marks a single line done (see ``check_band_state``).

    mask_rig=False reconstructs what a campaign sent BEFORE the nadir mask existed, which
    is what a derived record has to match; see ``transform_record``. `label_type` counts
    one type of a multi-type file, and `range_gate` replays a recorded gate, as in
    ``count_labels``.
    """
    labels = 0
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                labels += len(transform_record(json.loads(line), min_confidence,
                                               max_confidence, mask_rig, label_type,
                                               range_gate)['labels'])
    return labels


def _recorded_range_gate(entry: Dict[str, Any], label_type: str, first: bool,
                         range_gates: Optional[Dict[str, Optional[float]]] = None) -> tuple:
    """(the range-gate cut a campaign entry is recorded and recounted under, whether to write
    `range_gate_deg`) for write_submission_record (issue #192).

    `range_gates[label_type]`, when given, is what this run applied; otherwise a first
    campaign takes the spec's gate and a resume keeps the entry's own (absent = None, a
    campaign sent ungated), exactly as `rig_masked` is kept. The key is written for a type
    whose spec has a gate, or an entry that already holds it (or a non-null cut), never
    otherwise, so a CurbRamp record gains no key.
    """
    spec_gate = spec_for(label_type).min_depression_deg
    if range_gates is not None and label_type in range_gates:
        gate = range_gates[label_type]
    elif first:
        gate = spec_gate
    else:
        gate = entry.get('range_gate_deg')
    return gate, (spec_gate is not None or 'range_gate_deg' in entry or gate is not None)


def _ungated_on_sent(input_file: Path, lines: Set[int], pano_ids: Set[str],
                     min_confidence: float, mask_rig: bool, label_type: Optional[str],
                     range_gate: RangeGate) -> tuple:
    """(labels, panos): the labels the sent `lines` would have carried, at this campaign's own
    floor, rig mask and range gate, on the panos in `pano_ids` (the gate's no-pixel panos,
    whose labels the gate dropped), and which of those panos the sent lines hold."""
    labels, panos = 0, set()
    if not pano_ids or not lines:
        return 0, []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_number, line in enumerate(f, 1):
            if line_number in lines and line.strip():
                rec = json.loads(line)
                pid = (rec.get('pano') or {}).get('panorama_id')
                if pid in pano_ids:
                    panos.add(pid)
                    labels += len(transform_record(rec, min_confidence, None, mask_rig,
                                                   label_type, range_gate)['labels'])
    return labels, sorted(panos)


def _gate_entry(previous: Dict[str, Any], value: Dict[str, Any],
                recount: Optional[Any] = None) -> Dict[str, Any]:
    """The `crosswalk_gate` entry to write over a campaign entry's previous one. A gate rebuilt
    under the same rule (after a pure append, say) has a new sha256; the ones it replaced are
    kept in `superseded_gate_sha256`, so the record still names every gate file that judged a
    sent line.

    `ungated_dropped` is recounted over the sent lines (`recount(pano_ids)` ->
    (labels, panos), at the campaign's own floor) and carried over from the previous entry, so
    it survives a rebuild in which those panos were fetched and judged a drop after all."""
    value = dict(value)
    old = previous.get('crosswalk_gate') or {}
    old_u, new_u = old.get('ungated_dropped') or {}, value.get('ungated_dropped') or {}
    if (old_u or new_u) and recount is not None and not value.get('overridden'):
        labels, panos = recount(set(old_u.get('panos') or []) | set(new_u.get('panos') or []))
        value['ungated_dropped'] = {'flag': new_u.get('flag') or old_u.get('flag'),
                                    'labels': labels, 'panos': panos}
    superseded = list(old.get('superseded_gate_sha256') or [])
    if old.get('gate_sha256') and old['gate_sha256'] != value.get('gate_sha256'):
        superseded.append(old['gate_sha256'])
    if superseded:
        value['superseded_gate_sha256'] = superseded
    return value


def _gate_text_of(value: Optional[Dict[str, Any]]) -> str:
    """A recorded `crosswalk_gate` value as the messages print it."""
    if not value:
        return "none (sent before the gate existed)"
    if value.get('overridden'):
        return "none (--no-crosswalk-gate)"
    second = ' with --second-view' if (value.get('grouping') or {}).get('second_view') else ''
    return f"{value.get('rule')}{second} (segmenter {(value.get('segmenter') or {}).get('revision', '?')[:12]})"


def check_send_gate_on_resume(record: Dict[str, Any], endpoint_url: str,
                              file_types: list, gate_values: Dict[str, Dict[str, Any]],
                              record_path: Path, send_gates: Dict[str, Any],
                              input_file: Path) -> Optional[str]:
    """Refuse (ValueError) to resume a campaign under another send gate than it was sent under.

    A gate only removes labels, and PS is insert-only, so a campaign that changed its gate
    mid-way would hold part of the city under each, and its record could count only one.
    Two things must hold, against the campaign entry (the endpoint entry of a single-type file,
    `types[T]` of a multi-type one):

    - the same RULE (crosswalk_gate.same_rule: rule, radius, segmenter, no-pixels policy). A
      recorded entry without `crosswalk_gate` was sent before the gate existed, which reads as
      ungated, the same as --no-crosswalk-gate: Juneau resumes only under that flag;
    - the same VERDICTS. A gate file other than the recorded one (rebuilt after a gap-fill
      append, a retried fetch, or on another machine) resumes only if it judges every line the
      results file had at the last record write (`verdicts_sha256` over `verdicts_lines`,
      crosswalk_gate.SendGate.verdict_digest) exactly as the recorded gate did: the sent lines
      AND the not-yet-sent ones. Binding the whole file fails closed and keeps the rule simple
      (docs/crosswalk-send-gate.md decision 10); the cost is that after a partial
      send (a --limit canary, an interrupt) a rebuild must reproduce every verdict, so retry
      fetches before the first send. Lines appended after the last write are free.

    Returns a note when a rebuilt gate was accepted on equal verdicts, else None.
    """
    endpoint = canonical_endpoint(endpoint_url)
    here = (record.get('endpoints') or {}).get(endpoint) or {}
    notes = []
    for label_type, value in sorted(gate_values.items()):
        entry = (here.get('types') or {}).get(label_type) if len(file_types) > 1 else here
        # A grouped campaign's entry is written before its first POST (process_jsonl_file), so
        # its lines may be live although the entry still counts none.
        if not entry or not (entry.get('submitted_lines') or is_grouped(entry)):
            continue
        recorded = entry.get('crosswalk_gate')
        if not crosswalk_gate.same_rule(recorded, value):
            current = None if value.get('overridden') else value
            raise ValueError(
                f"{record_path.name} says the {label_type} campaign to {endpoint} was sent under "
                f"send gate {_gate_text_of(recorded)}, but this run applies "
                f"{_gate_text_of(current)}. A gate removes labels and PS is insert-only, so "
                f"switching rules mid-campaign leaves the city under two rules and the record "
                f"unable to count what is live. Finish the campaign under the rule it started "
                f"with{' (--no-crosswalk-gate)' if crosswalk_gate.same_rule(recorded, None) else ''}"
                + (". No option overrides this." if is_grouped(entry) or value.get('grouping') else
                   ", or start a new campaign under a new name. --ignore-submission-guard overrides."))
        if value.get('overridden') or recorded.get('gate_sha256') == value.get('gate_sha256'):
            continue
        lines = recorded.get('verdicts_lines')
        gate = send_gates[label_type]
        same = (isinstance(lines, int) and recorded.get('verdicts_sha256')
                and gate.verdict_digest(input_file, lines) == recorded['verdicts_sha256'])
        if not same and is_grouped(entry):
            raise ValueError(
                f"{gate.path.name} picks other crosswalk detections than the {label_type} campaign "
                f"to {endpoint} started with ({record_path.name}). Sending on would label some "
                f"crosswalks twice. Restore the {gate.path.name} it started with (tracked in git); "
                f"after an append, run scripts/crosswalk_grouping.py with that file in place.")
        if not same:
            raise ValueError(
                f"{record_path.name} says the {label_type} campaign to {endpoint} was sent under "
                f"gate file sha256 {str(recorded.get('gate_sha256'))[:12]}..., and "
                f"{gate.path.name} is now {gate.sha256[:12]}... with different keep/drop verdicts "
                f"somewhere in the {lines} line(s) the file had when the record was last written. "
                f"A campaign is bound to its gate's verdicts on all of those lines, sent or not "
                f"(a sent line's labels could otherwise differ from the recount, and an unsent "
                f"line's from what the campaign started under). To resume: restore the gate "
                f"file the campaign was sent under (tracked in git) if {input_file.name} is "
                f"unchanged; after a gap-fill append, rebuild on the machine whose "
                f"{gate.path.name}.cache.jsonl holds the earlier distances, so only new panos are "
                f"measured; a pano that has since gained pixels changes its verdict either way. "
                f"Otherwise start a new campaign under a new name, or hand-check and use "
                f"--ignore-submission-guard.")
        notes.append(f"{label_type}: {gate.path.name} was rebuilt "
                     f"({str(recorded.get('gate_sha256'))[:12]}... -> {gate.sha256[:12]}...) and "
                     f"judges all {lines} recorded line(s) exactly as before, so the campaign "
                     f"resumes under it.")
    return " ".join(notes) or None


def is_grouped(entry: Optional[Dict[str, Any]]) -> bool:
    """Was this campaign entry sent, or started, under --one-per-crossing (issue #210)?"""
    return bool(((entry or {}).get('crosswalk_gate') or {}).get('grouping'))


def crosswalk_entry(state: Dict[str, Any], multi_type: bool) -> Dict[str, Any]:
    """The Crosswalk campaign in one endpoint's entry of a submission record ({} = none)."""
    return ((state.get('types') or {}).get(CROSSWALK) if multi_type else state) or {}


# What reading a damaged record or sidecar can raise.
UNREADABLE = (OSError, ValueError, LookupError, AttributeError, TypeError)


def crosswalk_campaigns(record: Any, host: str) -> tuple:
    """([(url, whether it was grouped)] of the Crosswalk campaigns a submission record holds for this
    host, whether a part of the record cannot be read). Each entry is judged on its own, so a damaged
    one hides no other."""
    try:
        entries = list(record['endpoints'].items())
    except UNREADABLE:
        return [], True
    try:
        crosswalk, damaged = CROSSWALK in record_label_types(record), False
    except UNREADABLE:
        crosswalk, damaged = True, True
    found = []
    for url, state in entries:
        try:
            entry = crosswalk_entry(state, 'types' in state)
            if (is_grouped(entry) or crosswalk and entry.get('submitted_lines')) and (
                    curb_ramp_model_guard.host_of(url) == host):
                found.append((url, is_grouped(entry)))
            int(state['submitted_lines'])
        except UNREADABLE:
            damaged = True
    return found, damaged


def check_own_grouping(input_file: Path, record: Dict[str, Any], own: Dict[str, Any],
                       endpoint_url: str, grouped: bool, lines_sent: bool) -> None:
    """Refuse (ValueError, which no option overrides) to mix grouped (one label per crosswalk, issue
    #210) and ungrouped Crosswalk labels of ONE file on one server. `own` is the file's Crosswalk
    entry for exactly this endpoint; `lines_sent`, whether its sidecar holds any line."""
    endpoint, host = canonical_endpoint(endpoint_url), curb_ramp_model_guard.host_of(endpoint_url)
    record_path = submission_record_path(str(input_file))
    for url, was_grouped in crosswalk_campaigns(record, host)[0]:
        if was_grouped != grouped:
            raise ValueError(
                f"{record_path} records a Crosswalk campaign of this file to {url}, sent "
                f"{'with' if was_grouped else 'without'} --one-per-crossing. This send is "
                f"{'with' if grouped else 'without'} it and goes to the same host, {host}, so it "
                f"would label crosswalks twice. Finish that campaign the way it started, with "
                f"that URL. A server is its host name here: the scheme, the port and the case of "
                f"the letters do not count, so two servers on one machine are one. No option "
                f"overrides this.")
    if grouped and lines_sent and not is_grouped(own):
        raise ValueError(
            f"Crosswalk lines of {input_file.name} are marked sent, but not recorded as sent "
            f"to {endpoint} as one label per crosswalk, so going on "
            f"grouped would label crosswalks twice. Finish the campaign without "
            f"--one-per-crossing; or, if it was started with it and {record_path.name} was "
            f"lost since, restore that file first. No option overrides this.")
    # The mirror case. The sidecar is not in git and the record may not have been committed, so on
    # another machine the grouped file beside the results can be the only trace of a grouped
    # campaign. An ungrouped send therefore never starts or goes on beside one: whoever moves the
    # file away has said that nothing was sent through it.
    grouped_file = crosswalk_gate.gate_path_for(input_file, grouped=True)
    if not grouped and os.path.lexists(grouped_file):     # a dangling link counts
        raise ValueError(
            f"{grouped_file.name} lies beside {input_file.name}, and this send is without "
            f"--one-per-crossing. If Crosswalk labels of this file were sent to {endpoint} with it, "
            f"this would label crosswalks twice: restore {record_path.name} and its sidecar (the "
            f"sidecar is not in git: copy it from the machine that sent) and go on with "
            f"--one-per-crossing. Until both are back, send nothing: with both gone, "
            f"--one-per-crossing alone would send every line again, and with only the record back, "
            f"--ignore-submission-guard would. If none were, move {grouped_file.name} away and run "
            f"this again. No option overrides this.")


def unrecorded_sidecars(input_file: Path) -> list:
    """[why] for every sidecar near this file (curb_ramp_model_guard.files_near), but the one this
    run resumes from, that holds lines no submission record counts, as a run killed before it wrote
    its record leaves behind, or that cannot be read. Where those lines went is unknown. One whose
    results file is there, whole, and has no Crosswalk labels is passed over."""
    guard = curb_ramp_model_guard
    mine = guard.identity(type_sidecar_path(str(input_file), CROSSWALK)
                          if len(file_label_types(input_file)) > 1 else f'{input_file}.submitted')
    found = []
    for path in guard.files_near(input_file, '.submitted'):
        try:
            # A folder here cannot be listed; the search for records reports it.
            if guard.identity(path) == mine or path.is_dir() or not _holds_unrecorded_lines(path):
                continue
            found.append(f"{path} holds sent lines that no submission record counts: if that send is "
                         f"still running, wait; if it was killed, finish it; if the sidecar was "
                         f"renamed aside, give it a name that does not end in .submitted")
        except UNREADABLE as e:
            found.append(f"{path} cannot be read as a sidecar ({e}), so what it sent is unknown: "
                         f"repair it, or, if it is not one, rename it")
    return found


def _holds_unrecorded_lines(path: Path) -> bool:
    """unrecorded_sidecars' test of one sidecar: may it hold Crosswalk lines that its results file's
    submission record does not count?"""
    name, label_type, band = re.fullmatch(
        r'(.*?)(?:\.type-(\w+)|\.band-([-.\d]+))?\.submitted', path.name).groups()
    if label_type not in (None, CROSSWALK) or not path.read_bytes().strip():
        return False
    results = path.with_name(name)
    try:
        record = load_submission_record(submission_record_path(str(results)))
    except ValueError:
        record = {}
    lines, others = _sidecar_lines(path)
    counted = {recorded_line_count(record, url, band, label_type)
               for url in record.get('endpoints', ())}
    if not others and len(lines) in counted:
        return False
    # Passed over only if a whole results file says there are none: one that is missing, empty or not
    # JSON throughout does not say (file_label_types would read it as CurbRamp).
    if not results.exists():
        return True
    with open(results, encoding='utf-8') as f:
        try:
            types = [record_types(json.loads(line)) for line in f if line.strip()]
        except (ValueError, AttributeError, TypeError):
            return True
    return not types or any(CROSSWALK in t for t in types)


def check_one_per_crossing(input_file: Path, endpoint_url: str, grouped: bool) -> None:
    """Refuse (ValueError) a grouped Crosswalk send (one label per crosswalk, issue #210) to a
    server that another campaign near this file (curb_ramp_model_guard.files_near) sent Crosswalk
    labels to, or may have; and an ungrouped one beside a grouped one. PS refuses a second send of
    a pano, but not a second label for a crosswalk another pano already labeled. The one refusal
    names every such campaign, because one flag overrides them all. A server is its host, however
    the URL is written. A campaign sent from elsewhere, with neither record nor sidecar here, stays
    invisible."""
    guard = curb_ramp_model_guard
    host, endpoint = guard.host_of(endpoint_url), canonical_endpoint(endpoint_url)
    own = guard.identity(submission_record_path(str(input_file)))
    problems = []
    for path in guard.files_near(input_file, '.submission.json'):
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
        except UNREADABLE:
            record = None
        campaigns, damaged = crosswalk_campaigns(record, host)
        for url, was_grouped in campaigns:
            # This file's own entry for this endpoint is the business of the same-file checks.
            if (was_grouped or grouped) and (url != endpoint or guard.identity(path) != own):
                how = 'as one label per crosswalk' if was_grouped else 'ungrouped'
                problems.append(f"{path} records a Crosswalk campaign to {url}, sent {how}")
        if damaged and grouped:
            problems.append(f"{path} cannot be read{' in full' if campaigns else ''}, so what it sent "
                            f"is unknown: repair it")
    if grouped:
        problems += unrecorded_sidecars(input_file)
    if problems:
        raise ValueError(
            f"{'. '.join(problems)}. Together with this {'grouped' if grouped else 'ungrouped'} send "
            f"to {host}, that could label crosswalks twice. --ignore-submission-guard overrides all "
            f"of it ({len(problems)}), once you know that each went to another server or covers "
            f"other streets.")


class RecordNotWritten(Exception):
    """The submission record could not be written; `text` is what it should hold."""

    def __init__(self, text: str, error: OSError):
        super().__init__(str(error))
        self.text = text


def write_submission_record(record_path: Path, input_file: Path, digest: str, total_lines: int,
                            total_bytes: int, submitted_lines: Set[int], endpoint_url: str,
                            min_confidence: float, previous: Dict[str, Any],
                            check: Optional[Dict[str, Any]] = None,
                            max_confidence: Optional[float] = None,
                            live_override: Optional[str] = None,
                            decode: Any = DECODE_ARGMAX,
                            decode_override: Optional[str] = None,
                            border: Any = BORDER_EXCLUDE,
                            border_override: Optional[str] = None,
                            types: Optional[Dict[str, tuple]] = None,
                            min_confidence_from: Optional[str] = None,
                            label_types: Optional[list] = None,
                            type_frames: Optional[Dict[str, Dict[str, Any]]] = None,
                            store_note: Optional[str] = None,
                            range_gates: Optional[Dict[str, Optional[float]]] = None,
                            send_gates: Optional[Dict[str, Any]] = None,
                            gate_values: Optional[Dict[str, Dict[str, Any]]] = None,
                            band_override: Optional[str] = None,
                            sent_types: Optional[set] = None,
                            credit: Optional[Dict[str, str]] = None,
                            precision: Any = PRECISION_FP32,
                            precision_override: Optional[str] = None) -> None:
    """Record what went where, so a campaign survives the loss of its sidecar.

    One entry per endpoint - a campaign legitimately hits a test instance before prod, and
    each server's count is its own. Both counts come from the sidecar and the file, never
    from this run's tallies, so the record and the sidecar cannot disagree. Small and stable
    enough to commit, unlike the sidecar and the JSONL, which are gitignored run state - so
    it also answers "what did we submit to that server, and when?" long after the run
    directory is gone.

    A multi-type file (issue #168) passes `types` = {T: (that type's sidecar lines, its
    min_confidence)}: each type gets `endpoints[ep].types[T]` = {submitted_lines,
    labels_submitted, min_confidence, rig_masked, timestamps}, the same shape a band entry
    has, and the endpoint entry sums them: `submitted_lines` counts the lines ANY type was
    sent for (a half-sent line's pano is live), `labels_submitted` is the sum, and
    `min_confidence` is the lowest type's, with `min_confidence_from` saying whether an
    explicit --min-confidence set every type ("flag") or each type's operational threshold
    did ("per_type_default"). A single-type file writes none of these keys, so its record
    is byte-identical to before #168.

    A file that is not CurbRamp-only also records `label_types` (the types it sent, so a
    Crosswalk-only record is not read as a CurbRamp one) and `type_frames` = {T: {decode,
    border}} for every type but CurbRamp (type_frame_record_values): the frame guards compare
    a type only with campaigns that sent it. The top-level detection_decode / detection_border
    keep describing CurbRamp, and are absent when the file has none.

    Every campaign entry that carries `rig_masked` (the endpoint entry, a band, `types[T]`)
    also carries `range_gate_deg` (issue #192): the range-gate cut it was sent under, or null.
    The key is written only for a type whose spec has a gate, or an entry that already holds
    it, so every CurbRamp record stays byte-identical; absent reads as null (ungated). The
    value follows `rig_masked`'s rule (see _recorded_range_gate): a first campaign records
    the spec's gate, a resume keeps the recorded one, and the recount uses that value.
    `range_gates` = {T: the cut this run applied} overrides it per type; process_jsonl_file
    passes it, and it differs from the recorded cut only when range_gate_on_resume has
    proven the change safe (adoption).

    `send_gates` = {T: the crosswalk_gate.SendGate this run applied} and `gate_values` = {T:
    the `crosswalk_gate` entry to record} cover a type with a send gate (Crosswalk): the
    campaign entry (the endpoint entry of a single-type file, `types[T]` of a multi-type one)
    gets `crosswalk_gate` = the rule, the segmenter revision and the gate file's sha256, or
    {overridden, reason} under --no-crosswalk-gate, and its labels are recounted through the
    same gate. Absent for every type without a send gate, so a CurbRamp record is unchanged.

    `band_override` is why a band was refused before --allow-band-old-server let it through
    (check_band_server); it goes on the band's entry as `old_server_override`.

    `sent_types` are the types this run sent (None = all). The others were only caught up with
    their sidecars, so their send times stay: position_check.live_positions reads the newest
    one as the campaign that placed a pano. An entry that had none gets this run's time, the
    latest its lines can have been sent.

    `credit` (UnclaimedLines.credit) says which counts hold lines that a person, not a run,
    says went to this endpoint; it goes on the endpoint's entry as `credited_by_hand`.
    """
    send_gates = send_gates or {}
    gate_values = gate_values or {}
    now = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    single_type = label_types[0] if label_types else CURB_RAMP
    endpoint = canonical_endpoint(endpoint_url)
    states = dict(previous.get('endpoints') or {})
    state = dict(states.get(endpoint) or {})

    def sent_at(entry, sent=sent_types is None or bool(sent_types)):   # its last send time
        return now if sent else entry.get('last_submission_utc', now)
    if max_confidence is not None:
        # A band campaign (issue #20) on top of the base one: its own line count and label
        # count under `bands`, recounted from ITS sidecar. Once it covers the whole file the
        # server holds everything down to the band's floor, so the endpoint's threshold and
        # label total move down with it - the base count is kept as recorded, since the base
        # sidecar may legitimately have been moved aside since.
        key = band_key(min_confidence, max_confidence)
        # A band normally sits on a recorded base campaign, so `state` already carries the
        # base's counts. It can be reached without one via --ignore-submission-guard on a
        # file that has no record (the reinfer -> band route before it wrote one), and the
        # branch below would then write an endpoint entry with `bands` but no
        # `submitted_lines` - a shape load_submission_record refuses as unreadable, which
        # strands the campaign entirely. Write the honest 0 instead, so the next run says
        # "holds 0 of N lines, finish the base campaign first" and can still be repaired.
        state.setdefault("submitted_lines", 0)
        state.setdefault("labels_submitted", 0)
        bands = dict(state.get('bands') or {})
        band = dict(bands.get(key) or {})
        gate, write_gate = _recorded_range_gate(band, single_type, not band, range_gates)
        band_masked = True if not band else bool(band.get('rig_masked', False))
        band['rig_masked'] = band_masked
        if write_gate:
            band['range_gate_deg'] = gate
        band_labels = count_labels(input_file, submitted_lines, min_confidence,
                                   max_confidence, mask_rig=band_masked, range_gate=gate)
        was_complete = band.get('submitted_lines', 0) >= total_lines
        band.update({
            "submitted_lines": len(submitted_lines),
            "labels_submitted": band_labels,
            "first_submission_utc": band.get('first_submission_utc', now),
            "last_submission_utc": sent_at(band),
            "last_run_host": socket.gethostname(),
        })
        if band_override is not None:
            band["old_server_override"] = {"overridden": True, "reason": band_override,
                                           "at_utc": now}
        bands[key] = band
        state["bands"] = bands
        if len(submitted_lines) >= total_lines and not was_complete:
            state["labels_submitted"] = state.get('labels_submitted', 0) + band_labels
            state["min_confidence"] = min_confidence
        state["last_submission_utc"] = sent_at(state)
        state["last_run_host"] = socket.gethostname()
    elif types is not None:
        type_states = dict(state.get('types') or {})
        for label_type, (lines, confidence) in sorted(types.items()):
            type_state = dict(type_states.get(label_type) or {})
            if not lines and not type_state and not (gate_values.get(label_type) or {}).get('grouping'):
                continue   # never sent to this endpoint: no entry, as for a band
            # As for the base entry below: a type's first campaign records how it is sent,
            # and a resume keeps what the record says. The mask only exists for types whose
            # spec applies it (DetectorSpec.mask_rig).
            first = 'submitted_lines' not in type_state
            masked = (spec_for(label_type).mask_rig if first
                      else bool(type_state.get('rig_masked', False)))
            gate, write_gate = _recorded_range_gate(type_state, label_type, first, range_gates)
            entry = {
                "submitted_lines": len(lines),
                "labels_submitted": count_labels(input_file, lines, confidence,
                                                 mask_rig=masked, label_type=label_type,
                                                 range_gate=gate,
                                                 send_gate=send_gates.get(label_type)),
                "min_confidence": confidence,
                "rig_masked": masked,
            }
            if write_gate:
                entry["range_gate_deg"] = gate
            if label_type in gate_values:
                entry["crosswalk_gate"] = _gate_entry(
                    type_state, gate_values[label_type],
                    lambda ids, lines=lines, c=confidence, m=masked, t=label_type, g=gate:
                        _ungated_on_sent(input_file, lines, ids, c, m, t, g))
            type_state.update(entry)
            type_state.update({
                "first_submission_utc": type_state.get('first_submission_utc', now),
                "last_submission_utc": sent_at(
                    type_state, sent_types is None or label_type in sent_types),
                "last_run_host": socket.gethostname(),
            })
            type_states[label_type] = type_state
        sent_any = set().union(*(lines for lines, _ in types.values()))
        state.update({
            "submitted_lines": len(sent_any),
            "labels_submitted": sum(t['labels_submitted'] for t in type_states.values()),
            "min_confidence": min(t['min_confidence'] for t in type_states.values()),
            "min_confidence_from": min_confidence_from,
            "first_submission_utc": state.get('first_submission_utc', now),
            "last_submission_utc": sent_at(state),
            "last_run_host": socket.gethostname(),
            "types": type_states,
        })
    else:
        # A campaign that started before the nadir mask existed shipped rig labels, and they
        # are live; recounting it with the mask on would silently understate the server's
        # contents - and that count is load-bearing, since reinfer.write_derived_record
        # refuses a band when it disagrees. So the record remembers how it was produced.
        # The range gate (#192) is remembered the same way.
        first = 'submitted_lines' not in state
        base_masked = True if first else bool(state.get('rig_masked', False))
        gate, write_gate = _recorded_range_gate(state, single_type, first, range_gates)
        state["rig_masked"] = base_masked
        if write_gate:
            state["range_gate_deg"] = gate
        if single_type in gate_values:
            state["crosswalk_gate"] = _gate_entry(
                state, gate_values[single_type],
                lambda ids: _ungated_on_sent(input_file, submitted_lines, ids, min_confidence,
                                             base_masked, None, gate))
        state.update({
            "submitted_lines": len(submitted_lines),
            "labels_submitted": count_labels(input_file, submitted_lines, min_confidence,
                                             mask_rig=base_masked, range_gate=gate,
                                             send_gate=send_gates.get(single_type)),
            "min_confidence": min_confidence,
            "first_submission_utc": state.get('first_submission_utc', now),
            "last_submission_utc": sent_at(state),
            "last_run_host": socket.gethostname(),
        })
    if check is not None:  # the position verdict this campaign shipped under
        if check.get('overridden'):
            verdict = {"overridden": True, "reason": check.get('reason')}
        else:
            verdict = {"checked_at": check.get('checked_at'),
                       "results_sha256": check.get('results_sha256'),
                       "flagged": len(check.get('flagged_sequences') or [])}
        if max_confidence is not None:
            # A band's verdict belongs to the BAND, not to the base campaign. They differ in
            # practice: the documented route for a band on a city whose base campaign already
            # shipped under a clean check is --ignore-position-check (the band inherits the
            # positions that are already live, so re-litigating them buys nothing). Writing
            # that at endpoint level would replace the base campaign's honest verdict with
            # {"overridden": true} and leave the record claiming it shipped ungated.
            state["bands"][band_key(min_confidence, max_confidence)]["position_check"] = verdict
        else:
            state["position_check"] = verdict
    if live_override is not None:
        # --reposition-live-city: this campaign moved panos that already carried live labels
        # here (check_live_positions). The record keeps the reason, so "why did every label
        # in this city move on that date?" is answerable from git.
        state["reposition_live_city"] = {"overridden": True, "reason": live_override,
                                         "at_utc": now}
    if credit:
        state["credited_by_hand"] = {**(state.get("credited_by_hand") or {}), **credit,
                                     "at_utc": now}
    states[endpoint] = state
    record = {
        "input_file": input_file.name,
        "sha256": digest,
        "total_lines": total_lines,
        # The length the digest covers, so that a later hash mismatch can be proven to be a
        # pure append (a gap-fill) rather than an edit - see append_check.
        "total_bytes": total_bytes,
        "endpoints": states,
    }
    # Which types the campaign sent, and every non-CurbRamp type's frame (#168). Written only
    # for a file that is not CurbRamp-only, so a CurbRamp record stays byte-identical.
    if label_types is not None and list(label_types) != [CURB_RAMP]:
        record["label_types"] = sorted(label_types)
    if type_frames:
        record["type_frames"] = type_frames
    # The peak decode the file's labels were placed under (#111; decode_record_value): a name,
    # or the full {decode: records} mix. Written only when it is not plain argmax, so argmax
    # records are byte-identical to before and every record without the key reads as argmax.
    if decode != DECODE_ARGMAX:
        record["detection_decode"] = decode
    if decode_override is not None:
        record["mixed_decode_override"] = {"reason": decode_override, "at_utc": now}
    elif previous.get("mixed_decode_override"):
        record["mixed_decode_override"] = previous["mixed_decode_override"]
    # The border rule (#130; border_record_value), the same way: written only when it is not
    # plain exclude, so exclude records stay byte-identical to before #130.
    if border != BORDER_EXCLUDE:
        record["detection_border"] = border
    if border_override is not None:
        record["mixed_border_override"] = {"reason": border_override, "at_utc": now}
    elif previous.get("mixed_border_override"):
        record["mixed_border_override"] = previous["mixed_border_override"]
    # The precision of every type in the file (check_detection_precision), the same way.
    if precision != PRECISION_FP32:
        record[PRECISION_KEY] = precision
    if precision_override is not None:
        record["mixed_precision_override"] = {"reason": precision_override, "at_utc": now}
    elif previous.get("mixed_precision_override"):
        record["mixed_precision_override"] = previous["mixed_precision_override"]
    # Why a store-built file was let through (check_store_built: type-aware pass, #169, or
    # --allow-store-file), kept across later runs like the overrides above.
    if store_note is not None:
        record["store_built"] = {"reason": store_note, "at_utc": now}
    elif previous.get("store_built"):
        record["store_built"] = previous["store_built"]
    # Written whole-or-not-at-all: a crash mid-write would leave a truncated file, and an
    # unreadable record refuses the next run (load_submission_record). LF regardless of
    # platform, since the file is committed.
    text = json.dumps(record, indent=2) + "\n"
    tmp_path = record_path.with_name(record_path.name + ".tmp")
    try:
        with open(tmp_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
        os.replace(tmp_path, record_path)
    except OSError as e:
        with suppress(OSError):     # a full disk can refuse this too
            tmp_path.unlink(missing_ok=True)
        raise RecordNotWritten(text, e) from e


def process_jsonl_file(
    file_path: str,
    endpoint_url: str = DEFAULT_ENDPOINT_URL,
    api_key: Optional[str] = None,
    dry_run: bool = False,
    min_confidence: Optional[float] = None,
    limit: Optional[int] = None,
    ignore_guard: bool = False,
    ignore_position_check: bool = False,
    max_confidence: Optional[float] = None,
    reposition_live_city: bool = False,
    allow_store_file: bool = False,
    allow_mixed_decode: bool = False,
    allow_mixed_border: bool = False,
    no_crosswalk_gate: bool = False,
    drop_ungated: bool = False,
    allow_band_old_server: bool = False,
    allow_mixed_precision: bool = False,
    one_per_crossing: bool = False,
) -> None:
    """
    Process a JSONL file containing detections from main.py by reading each line and sending
    POST requests to PS.

    Args:
        file_path: Path to the JSONL file to process.
        endpoint_url: The endpoint URL to send POST requests to.
        api_key: Optional Project Sidewalk internal API key, forwarded to each request (see
            ``send_to_project_sidewalk``).
        dry_run: If True, print the transformed payloads instead of POSTing them, and do not
            record submission progress.
        min_confidence: Only detections at/above this confidence are submitted as labels
            (see ``transform_record``). None (the default) is the operational threshold of
            the type's DetectorSpec (0.30 for CurbRamp); on a multi-type file each type gets
            its own, and an explicit value applies to every type.
        limit: Stop after this many records are TOUCHED *this run*; already-submitted lines
            don't count against it, so successive capped runs walk the file. "Touched", not
            "POSTed": in band mode a record with nothing in the band is marked done without
            a request (see ``max_confidence``) and still counts, so a capped band run
            advances through the file by `limit` lines whatever the label counts are.
        ignore_guard: Submit even when the submission record disagrees with the resume
            sidecar (see ``check_resume_state``).
        ignore_position_check: Submit a Mapillary file whose pano-position check is missing,
            stale or flagged (see ``check_position_state``).
        max_confidence: Send a BAND, ``min_confidence <= c < max_confidence``, on top of a
            complete campaign at exactly ``max_confidence`` (issue #20). Records with no band
            label are not POSTed (the server already holds them as checked) but are marked
            done in the band's own sidecar, ``<file>.band-<min>-<max>.submitted``. Refused
            before the first POST unless ``allow_band_old_server``.
        reposition_live_city: Submit a file whose panos sit at other coordinates than
            where the newest campaign on this endpoint put the same panos - which duplicates
            live labels unless they are retired (soft-deleted) in the database first (see
            ``check_live_positions``). A whole-city decision.
        allow_store_file: Submit a file rebuilt from the Project Sidewalk pano store (see
            ``check_store_built``), whose labels are the city's live ones.
        allow_mixed_decode: Submit a file that mixes peak decodes, or whose decode differs
            from campaigns already recorded beside it (see ``check_detection_decode``).
        allow_mixed_border: The same for peak border rules (see ``check_detection_border``).
        no_crosswalk_gate: Send a type with a send gate (Crosswalk) WITHOUT it. By default
            such a type is sent only through the gate file built for this exact file
            (crosswalk_gate.load_for_send), and a missing, stale or other-rule gate refuses
            the run. The override is written into the submission record.
        one_per_crossing: Send Crosswalk through the grouped gate file, one label per crosswalk
            (issue #210; crosswalk_gate.load_for_send with grouped=True). The campaign's record
            entry is then written before the first POST.
        drop_ungated: Send through a gate that lists panos it could not judge (no pixels
            after retries), dropping their labels; refused without it. Recorded.
        allow_band_old_server: Send a band, which a server from v11.19.0 on rejects (see
            ``check_band_server``). Only for a server known to be older; every other band
            guard still applies. Recorded on the band's entry.
        allow_mixed_precision: Submit a file that mixes fp32 and fp16 detections, or whose
            precision differs from the city's live campaigns (``check_detection_precision``).
    """
    input_file = Path(file_path)

    # Validate file exists.
    if not input_file.exists():
        print(f"Error: File '{file_path}' does not exist.")
        return

    # Fail before opening the file: a cleartext key leaks on the very first request.
    check_endpoint_security(endpoint_url, None if dry_run else api_key)

    # A type that is only a proposal (#220) is never sent. No flag overrides this: approving the
    # type means taking it out of registry.DRY_RUN_ONLY.
    if not dry_run:
        blocked = dry_run_only_in_file(input_file)
        if blocked:
            raise ValueError(f"{input_file.name} holds {', '.join(blocked)} labels, which may only be "
                             f"dry-run (detectors.registry.DRY_RUN_ONLY): sending them is not approved.")

    # A record of unknown provenance can never land (issue #39); say so before sending any.
    if not dry_run:
        check_model_provenance(input_file)

    # A missing-ramp label must be on the curb, not at the map's point (#169).
    try:
        check_missing_ramps_placed(input_file)
    except ValueError as e:
        if not dry_run:
            raise
        print(f"NOTE (dry run, placement): a real run would REFUSE: {e}")

    # A run rebuilt from the pano store holds the city's live labels (issue #56). Dry runs
    # are exempt; the override downgrades the refusal to a warning. A store-built file with
    # no CurbRamp labels passes (#169), and the reason is printed and recorded.
    store_note: Optional[str] = None
    if not dry_run:
        try:
            store_note = check_store_built(input_file)
        except ValueError as e:
            if not allow_store_file:
                raise
            print(f"WARNING (--allow-store-file): {e}")
            store_note = f"--allow-store-file: {e}"
        if store_note and not store_note.startswith("--allow-store-file"):
            print(f"NOTE (store guard): {store_note}")

    # One peak decode per file and per run directory (issue #111; check_detection_decode).
    # Dry runs are exempt; the override downgrades the refusal to a warning, and the record
    # then keeps the full decode mix and the reason, so later campaigns beside it see them.
    # Both checks are per label type (#168): the top-level values below are CurbRamp's, and
    # every other type's frame is recorded in `type_frames`.
    decode, decode_override = DECODE_ARGMAX, None
    type_frames: Dict[str, Dict[str, Any]] = {}
    if not dry_run:
        frame_counts = type_frame_counts(input_file)    # one parse for all four uses
        has_curb_ramp = CURB_RAMP in frame_counts
        type_frames = type_frame_record_values(input_file, frame_counts)
        try:
            decode = check_detection_decode(input_file, endpoint_url, frame_counts)
        except ValueError as e:
            if not allow_mixed_decode:
                raise
            print(f"WARNING (--allow-mixed-decode): {e}")
            decode = (decode_record_value(decodes_in_file(input_file)) if has_curb_ramp
                      else DECODE_ARGMAX)
            decode_override = str(e)

    # One peak border rule per file and per run directory (issue #130), the same way.
    border, border_override = BORDER_EXCLUDE, None
    if not dry_run:
        try:
            border = check_detection_border(input_file, endpoint_url, frame_counts)
        except ValueError as e:
            if not allow_mixed_border:
                raise
            print(f"WARNING (--allow-mixed-border): {e}")
            border = (border_record_value(borders_in_file(input_file)) if has_curb_ramp
                      else BORDER_EXCLUDE)
            border_override = str(e)

    # Which label types the file carries (issue #168). One: everything below is exactly the
    # single-type campaign it always was. Several: one POST per (line, type), one sidecar per
    # type, and per-type entries in the record.
    file_types = file_label_types(input_file)
    multi_type = len(file_types) > 1
    try:    # one curb-ramp model per server; no override flag
        try:
            own = load_submission_record(submission_record_path(file_path))
        except ValueError:      # unreadable. For the released model, the guard below decides
            if not (dry_run or ignore_guard):
                raise
            own = None
        curb_ramp_model_guard.check_curb_ramp_model(
            input_file, endpoint_url, file_types, min_confidence,
            {**({} if own == {} else {submission_record_path(file_path).name: own}),
             **curb_ramp_model_guard.recorded_campaigns(input_file)})
    except ValueError as e:
        if not dry_run:
            raise
        print(f"NOTE (dry run, curb-ramp model): a real run would REFUSE: {e}")
    # One precision per file and per city.
    precision, precision_override = PRECISION_FP32, None
    try:
        precision, precision_override = check_detection_precision(
            input_file, endpoint_url, file_types, own, allow_mixed_precision)
    except (ValueError, AttributeError) as e:   # the second: a neighbour's malformed record
        if not dry_run:
            raise
        print(f"NOTE (dry run, precision): a real run would REFUSE: {e}")
    if file_types != [CURB_RAMP] and max_confidence is not None:
        # Refused before check_band_state, whose checks are all about ONE threshold per line
        # and read the manifest's top-level storage floor, which is CurbRamp's.
        raise ValueError(
            f"{input_file.name} holds label types {', '.join(file_types)}; a band "
            f"(--max-confidence) is refused on any file that is not CurbRamp-only. Bands exist "
            f"for the legacy CurbRamp cities that went live at 0.55 before the operating point "
            f"moved to 0.30 (issue #20); any other campaign starts at each type's own "
            f"threshold.")
    min_confidence_from = 'flag' if min_confidence is not None else 'per_type_default'
    type_states: Optional[Dict[str, tuple]] = None
    if multi_type:
        type_states = {
            t: (load_submitted_lines(type_sidecar_path(file_path, t)),
                min_confidence if min_confidence is not None
                else spec_for(t).operational_confidence,
                type_sidecar_path(file_path, t))
            for t in file_types}
    elif min_confidence is None:
        min_confidence = spec_for(file_types[0]).operational_confidence
    if max_confidence is not None and not min_confidence < max_confidence:
        # main() can only check this when --min-confidence was given; the default is resolved
        # per type here, so the check is repeated (a dry run included) with the real value.
        raise ValueError(f"--min-confidence {min_confidence} must be below --max-confidence "
                         f"{max_confidence}: a band is [min, max).")

    # Asked before the band's other guards, whose advice (finish the base campaign, re-infer
    # the run) is wasted work on a server that takes no band. --ignore-submission-guard does
    # not cover it: that one is about the record and the sidecar.
    band_override: Optional[str] = None
    band_refusal: Optional[str] = None        # what a dry run says instead of refusing
    if max_confidence is not None:
        try:
            check_band_server(min_confidence, max_confidence)
        except ValueError as e:
            if allow_band_old_server:
                band_override = str(e)
                if not dry_run:
                    print(f"WARNING (--allow-band-old-server): {e}")
            elif dry_run:
                band_refusal = str(e)
                print(f"NOTE (dry run, band): a real run would REFUSE: {e}")
            else:
                raise

    # Load resume state: line numbers that already got a 200 on a previous run (or, for a
    # band campaign, lines already handled by that band - sent, or empty and skipped).
    sidecar_path = sidecar_path_for(file_path, min_confidence, max_confidence)
    submitted_lines = load_submitted_lines(sidecar_path)

    band = None if max_confidence is None else band_key(min_confidence, max_confidence)
    campaigns = ([(None, submitted_lines, sidecar_path)] if not multi_type else
                 [(t, lines, path) for t, (lines, _, path) in type_states.items()])

    def check_sidecars_settled():
        for t, _, path in campaigns:
            check_sidecar_settled(path, input_file, t or file_types[0],
                                  min_confidence if t is None else type_states[t][1],
                                  max_confidence)
    if not dry_run:
        check_sidecars_settled()

    # ...and check it still describes this file and this endpoint. A dry run POSTs nothing
    # and writes nothing, so it is exempt from all of it (it must stay usable on a stale
    # file or beside a broken record); the override downgrades every refusal to a warning
    # (and an unreadable record to a fresh one).
    record_path = submission_record_path(file_path)
    digest, total_lines, total_bytes = hash_and_count(input_file)

    # A missing-ramp corner goes to a server once, from one file (#169). No flag overrides this.
    corner_list: Optional[sent_corners.SentCorners] = None
    if NO_CURB_RAMP in file_types:
        try:
            corner_list = sent_corners.SentCorners(endpoint_url)
            corner_list.announce()
            corner_list.check(input_file, digest)
        except sent_corners.SentListError as e:
            if not dry_run:
                raise
            print(f"NOTE (dry run, sent corners): a real run would REFUSE: {e}")

    previous_record: Dict[str, Any] = {}
    append_note: Optional[str] = None
    own_record_trusted = True   # False once --ignore-submission-guard overrode a refusal
    credit: Dict[str, str] = {}   # lines the override says went to this endpoint
    try:
        if not dry_run:
            previous_record = load_submission_record(record_path)
            append_note = check_resume_state(previous_record, digest, submitted_lines,
                                             endpoint_url, min_confidence, input_file,
                                             record_path, sidecar_path, total_lines, total_bytes,
                                             max_confidence, type_states)
    except CampaignComplete as e:
        # Not a refusal: nothing is left to send, so stop here without POSTing and without
        # rewriting the record (which would only restate what it already says).
        print(f"Nothing to do: {e}")
        return
    except ValueError as e:
        if not ignore_guard:
            raise
        print(f"WARNING (--ignore-submission-guard): {e}")
        own_record_trusted = False
        credit = getattr(e, 'credit', {})

    # ...and that no pano would go out twice because it is on two lines.
    try:
        check_repeated_panos(input_file, campaigns, band)
    except ValueError as e:
        if dry_run:
            print(f"NOTE (dry run, repeated panos): a real run would REFUSE: {e}")
        elif not ignore_guard:
            raise
        elif credit:   # the refusal above asked for the flag: that is no word on this one
            raise ValueError(f"{e} Not on this run, where it answers whose the sidecar's lines "
                             f"are: mark the copies.") from e
        else:
            print(f"WARNING (--ignore-submission-guard): {e}")

    # The range gate each type is sent under (issue #192): its spec's, unless a campaign the
    # record already holds here was sent under another (range_gate_on_resume adopts the
    # spec's when no sent label is affected, else refuses; after an override it keeps the
    # recorded one). A dry run sends the spec's, and says what a real run would do instead.
    gates: Dict[str, Optional[float]] = {t: spec_for(t).min_depression_deg for t in file_types}
    gate_record = previous_record
    if dry_run:
        try:
            gate_record = load_submission_record(record_path)
        except ValueError:
            gate_record = {}   # unreadable: the real run's guard says so
    if gate_record:
        endpoint = canonical_endpoint(endpoint_url)
        here = (gate_record.get('endpoints') or {}).get(endpoint) or {}
        if max_confidence is not None:
            key = band_key(min_confidence, max_confidence)
            resumes = [(file_types[0], (here.get('bands') or {}).get(key) or {},
                        submitted_lines, min_confidence, f"band {key}")]
        elif multi_type:
            resumes = [(t, (here.get('types') or {}).get(t) or {}, lines, confidence, t)
                       for t, (lines, confidence, _) in type_states.items()]
        else:
            resumes = [(file_types[0], here, submitted_lines, min_confidence, file_types[0])]
        for label_type, entry, lines, confidence, campaign in resumes:
            try:
                gate, gate_note = range_gate_on_resume(
                    entry, label_type, input_file, lines, confidence, max_confidence, campaign,
                    endpoint, record_path, trusted=own_record_trusted)
            except ValueError as e:
                if dry_run:
                    print(f"NOTE (dry run, range gate): a real run would REFUSE: {e} This dry "
                          f"run shows the spec's gate.")
                    continue
                if not ignore_guard:
                    raise
                print(f"WARNING (--ignore-submission-guard): {e}")
                gate, gate_note = entry.get('range_gate_deg'), None
            if dry_run:
                if gate_note:
                    print(f"NOTE (dry run, range gate): a real run would "
                          f"{'adopt' if gate == gates[label_type] else 'keep'}: {gate_note} "
                          f"This dry run shows the spec's gate.")
                continue
            gates[label_type] = gate
            if gate_note:
                print(f"NOTE (range gate): {gate_note}")

    # The Crosswalk send gate (crosswalk_gate.py): a type whose spec names one is sent only
    # through the gate file built for this exact file. A missing, stale, malformed or other-rule
    # gate refuses, and so does a gate with panos it could not judge (no pixels) unless
    # --drop-ungated drops their labels; --no-crosswalk-gate sends the type ungated. Every
    # override is recorded. A dry run applies a gate that loads (with its no-pixel labels
    # dropped) and otherwise previews ungated, saying what a real run would do instead.
    send_gates: Dict[str, Any] = {}
    gate_values: Dict[str, Dict[str, Any]] = {}
    if one_per_crossing and no_crosswalk_gate:
        raise ValueError("--one-per-crossing needs the Crosswalk gate: drop --no-crosswalk-gate.")
    if one_per_crossing and CROSSWALK not in file_types:
        raise ValueError(f"--one-per-crossing: {input_file.name} holds no Crosswalk labels.")
    for t in file_types:
        if spec_for(t).send_gate is None:
            continue
        floor = type_states[t][1] if multi_type else min_confidence
        try:
            loaded, problem = crosswalk_gate.load_for_send(input_file, digest, total_bytes,
                                                           floor, one_per_crossing), None
        except crosswalk_gate.GateRefused as e:
            loaded, problem = None, e
        if no_crosswalk_gate:
            print(f"WARNING (--no-crosswalk-gate): {t} is sent WITHOUT its send gate"
                  + (f" ({problem})" if problem else "") + ".")
            gate_values[t] = {"overridden": True,
                              "reason": "--no-crosswalk-gate"
                                        + (f": {problem.short}" if problem else "")}
            continue
        if loaded is None:
            if dry_run and not one_per_crossing:
                print(f"NOTE (dry run, {t} send gate): a real run would REFUSE: {problem} This "
                      f"dry run shows {t} ungated.")
                continue
            raise ValueError(f"{problem}" + ("" if one_per_crossing else
                             f"  (--no-crosswalk-gate sends {t} without it, recorded)"))
        counts = loaded.counts
        print(f"{t} send gate: {loaded.path.name} ({loaded.identity['rule']}; keeps "
              f"{counts.get('sendable_keep', '?')} of {counts.get('sendable', '?')} sendable "
              f"candidates at or above {loaded.min_confidence}; "
              f"{counts.get('sendable_no_pixels', 0)} of them on "
              f"{len(loaded.no_pixels)} pano(s) without pixels).")
        if loaded.no_pixels:
            ids = sorted(loaded.no_pixels)
            what = (f"{loaded.path.name} could not judge {len(ids)} pano(s) (no pixels after "
                    f"retries: {', '.join(ids[:5])}{', ...' if len(ids) > 5 else ''}), which "
                    f"carry {counts.get('sendable_no_pixels', '?')} sendable {t} label(s) at or "
                    f"above the gate's floor {loaded.min_confidence}, across the whole file.")
            if drop_ungated:
                print(f"WARNING (--drop-ungated): {what} They are dropped, and the record lists "
                      f"the panos.")
            elif dry_run:
                print(f"NOTE (dry run, {t} send gate): a real run would REFUSE: {what} This dry "
                      f"run drops them.")
            else:
                raise ValueError(
                    f"{what} Rebuild the gate to retry the fetches (python "
                    f"scripts/build_crosswalk_gate.py {input_file.as_posix()}), or pass "
                    f"--drop-ungated to send without those labels; PS is insert-only, so a "
                    f"label dropped from a sent line is not sent later. The flag and the panos "
                    f"are recorded. Once a campaign has started, a rebuilt gate resumes it only "
                    f"if every verdict in the file is unchanged, so a pano that gains pixels then "
                    f"refuses the resume: retry before the first send.")
        send_gates[t] = loaded
        gate_values[t] = loaded.record_value(input_file, total_lines, drop_ungated)
    own_crosswalk = crosswalk_entry((gate_record.get('endpoints') or {}).get(
        canonical_endpoint(endpoint_url)) or {}, multi_type)
    if gate_values and (gate_record if dry_run else previous_record):
        try:
            gate_note = check_send_gate_on_resume(
                gate_record if dry_run else previous_record, endpoint_url, file_types,
                gate_values, record_path, send_gates, input_file)
            if gate_note:
                print(f"NOTE (send gate): {gate_note}")
        except ValueError as e:
            if dry_run:
                print(f"NOTE (dry run, send gate): a real run would REFUSE: {e}")
            elif not ignore_guard or one_per_crossing or is_grouped(own_crosswalk):
                raise
            else:
                print(f"WARNING (--ignore-submission-guard): {e} The record will recount every "
                      f"sent line under this run's gate, so its label count may no longer match "
                      f"what is live.")

    # ...and that no crosswalk gets a second label because grouped (issue #210) and other
    # Crosswalk labels meet on one server: first within this file, which nothing overrides...
    if CROSSWALK in file_types:
        try:
            check_own_grouping(input_file, gate_record, own_crosswalk, endpoint_url, one_per_crossing,
                               bool(type_states[CROSSWALK][0] if multi_type else submitted_lines))
        except ValueError as e:
            if not dry_run:
                raise
            print(f"NOTE (dry run, one label per crosswalk): a real run would REFUSE: {e}")
    # ...then beside every other campaign known here.
    if CROSSWALK in file_types:
        try:
            check_one_per_crossing(input_file, endpoint_url, one_per_crossing)
        except ValueError as e:
            if dry_run:
                print(f"NOTE (dry run, one label per crosswalk): a real run would REFUSE: {e}")
            elif not ignore_guard:
                raise
            elif credit:   # the flag answered another refusal: that is no word on this one
                raise ValueError(f"{e} Not on this run, where it answers whose the sidecar's lines "
                                 f"are.") from e
            else:
                print(f"WARNING (--ignore-submission-guard): {e}")

    # ...and that its pano positions were checked and passed (SidewalkWebpage#5361). Same
    # shape: a dry run is exempt, the override downgrades the refusal to a warning.
    position_state: Optional[Dict[str, Any]] = None
    try:
        if not dry_run:
            position_state = check_position_state(input_file, digest)
    except ValueError as e:
        if not ignore_position_check:
            raise
        print(f"WARNING (--ignore-position-check): {e}")
        # The record must say the gate was bypassed, and why — otherwise an overridden
        # Mapillary campaign is indistinguishable from an ungated GSV one.
        position_state = {'overridden': True, 'reason': str(e)}

    # ...and that it does not silently move panos that already carry live labels here
    # (issue #62). Same shape again; the override is recorded in the submission record.
    live_override: Optional[str] = None
    try:
        if not dry_run:
            check_live_positions(input_file, endpoint_url, own_record_trusted)
    except ValueError as e:
        if not reposition_live_city:
            raise
        print(f"WARNING (--reposition-live-city): {e}")
        live_override = str(e)

    sent_types: set = set()                   # keys of `campaigns` that this run added to

    def save_record():
        write_submission_record(
            record_path, input_file, digest, total_lines, total_bytes,
            submitted_lines, endpoint_url, min_confidence, previous_record,
            position_state, max_confidence, live_override, decode, decode_override,
            border, border_override,
            None if not multi_type else
            {t: (lines, confidence)
             for t, (lines, confidence, _) in type_states.items()},
            min_confidence_from if multi_type else None,
            file_types, type_frames, store_note, gates, send_gates, gate_values,
            band_override, sent_types=sent_types, credit=credit,
            precision=precision, precision_override=precision_override)

    if one_per_crossing and not dry_run:
        # Before the first POST, so that a run killed half-way leaves its rule on record and can
        # only be resumed the way it started, with the same picks (issue #210).
        try:
            save_record()
        except RecordNotWritten as e:
            raise ValueError(f"{record_path} could not be written ({e}), so nothing was sent.")

    success_count = 0
    empty_band_count = 0
    error_count = 0
    skipped_count = 0
    filtered_detections = 0
    held_detections = 0         # marked HOLD_KEY in the file (#220)
    gated_detections = {t: 0 for t in file_types if gates[t] is not None}   # issue #192
    send_gated = {t: 0 for t in send_gates}   # held back by a send gate (Crosswalk)
    gate_stop: Optional[str] = None           # a detection the gate holds no verdict for
    band_stop: Optional[str] = None           # PS refused a band on a pano that has labels
    sidecar_stop: Optional[str] = None        # the sidecar could not be written
    in_doubt: Optional[str] = None            # a POST that may or may not have been saved
    read_stop: Optional[str] = None           # the file (or a sidecar) could not be opened/read
    record_stop: Optional[str] = None         # the submission record could not be written
    sent_lines = {t: lines for t, lines, _ in campaigns}   # grows with the sidecars
    attempted = 0          # records touched this run; what --limit caps
    limit_reached = False
    interrupted = False

    print(f"Processing JSONL file: {file_path}")
    print(f"Target endpoint: {endpoint_url}")
    print(f"Auth: {'Bearer key supplied' if api_key else 'none (no key set)'}")
    if dry_run:
        print("DRY RUN: payloads will be printed, not sent.")
    if limit is not None:
        print(f"LIMIT: stopping after {limit} record(s) this run.")
    if submitted_lines:
        print(f"Resuming: {len(submitted_lines)} lines already submitted (per {sidecar_path.name}).")
    if multi_type:
        thresholds = (f"{min_confidence:g} for every type (--min-confidence)"
                      if min_confidence is not None else
                      ", ".join(f"{t} {c:g}" for t, (_, c, _) in type_states.items()))
        print(f"Label types: {', '.join(file_types)} - one submission per (line, type); "
              f"min confidence {thresholds}.")
        for t, (lines, _, path) in type_states.items():
            if lines:
                print(f"Resuming {t}: {len(lines)} lines already submitted (per {path.name}).")
    if append_note:
        print(f"APPEND: {append_note}")
    print("-" * 50)

    try:
        # A dry run records nothing, so don't create (or touch) the sidecar file(s). A
        # multi-type file writes one sidecar per type and never the whole-line one.
        with ExitStack() as stack:
            file = stack.enter_context(open(input_file, 'r', encoding='utf-8'))
            sidecars = {}
            if not dry_run:
                sidecars = {t: stack.enter_context(open_sidecar(path))
                            for t, _, path in campaigns}
            for line_number, line in enumerate(file, 1):
                line = line.strip()

                # Skip empty lines and lines submitted on a previous run. A multi-type line
                # is done once every type in the file is in its type's sidecar.
                if not line:
                    continue
                if not multi_type and line_number in submitted_lines:
                    skipped_count += 1
                    continue
                if multi_type and all(line_number in lines
                                      for lines, _, _ in type_states.values()):
                    skipped_count += 1
                    continue
                if multi_type:
                    # A line that ran fewer types than the file holds never passes the cheap
                    # test above; read it, and skip it if every type IT ran was sent. (main.py
                    # binds one type set per run, so such files are not written today.)
                    try:
                        pending = [t for t in record_types(json.loads(line))
                                   if line_number not in type_states[t][0]]
                    except Exception:
                        pending = None   # reported by the parse below
                    if pending == []:
                        skipped_count += 1
                        continue

                # Stop once this run has touched --limit records. Checked here, after the
                # resume skip, so a capped run always advances into unsubmitted lines.
                if limit is not None and attempted >= limit:
                    limit_reached = True
                    break
                attempted += 1

                try:
                    # Parse a line of JSON and convert to the PS payload format.
                    json_data = json.loads(line)

                    def payload_of(label_type, range_gate, send_gate=None):
                        """The PS payload of one type of this line (None: the single type)."""
                        if label_type is not None:
                            return transform_record(json_data, type_states[label_type][1], None,
                                                    label_type=label_type,
                                                    range_gate=range_gate,
                                                    send_gate=send_gate)
                        return transform_record(
                            json_data, min_confidence, max_confidence, range_gate=range_gate,
                            label_type=file_types[0] if 'label_types' in json_data else None,
                            send_gate=send_gate)
                    if multi_type:
                        # One payload per type that ran on this pano and is not yet sent
                        # (a resume after a half-sent line sends only the missing types).
                        parts = [(t, payload_of(t, gates[t], send_gates.get(t)))
                                 for t in record_types(json_data)
                                 if line_number not in type_states[t][0]]
                    else:
                        parts = [(None, payload_of(None, gates[file_types[0]],
                                                   send_gates.get(file_types[0])))]
                    # What the range gate held back (issue #192), counted apart from the
                    # confidence and rig filters: the same payload without the gate. Then
                    # what the send gate held back on top of it, the same way.
                    for label_type, part in parts:
                        t = label_type or file_types[0]
                        if t in send_gated:
                            held = (len(payload_of(label_type, gates[t])['labels'])
                                    - len(part['labels']))
                            send_gated[t] += held
                            filtered_detections -= held
                        if t in gated_detections:
                            held = (len(payload_of(label_type, False)['labels'])
                                    - len(payload_of(label_type, gates[t])['labels']))
                            gated_detections[t] += held
                            filtered_detections -= held
                except json.JSONDecodeError as e:
                    error_count += 1
                    print(f"Line {line_number}: Invalid JSON - {e}")
                    continue
                except crosswalk_gate.MissingVerdict as e:
                    # Not a per-line error: the gate does not describe this file's detections,
                    # so stop here (nothing of this line is sent) and fail the run below.
                    gate_stop = f"Line {line_number}: {e}"
                    break
                except Exception as e:
                    error_count += 1
                    print(f"Line {line_number}: Unexpected error - {e}")
                    continue

                for label_type, payload in parts:
                    where = (f"Line {line_number}" if label_type is None
                             else f"Line {line_number} ({label_type})")
                    landed, outcome = False, "was NOT sent"
                    try:
                        stored = (json_data.get('detections', []) if label_type is None
                                  else detections_of_type(json_data, label_type))
                        marked = sum(HOLD_KEY in d for d in stored)
                        held_detections += marked
                        filtered_detections += len(stored) - marked - len(payload['labels'])

                        if max_confidence is not None and not payload['labels']:
                            # Nothing in the band for this pano: the server already has it as
                            # "checked", so no POST - but the band's sidecar still marks the
                            # line handled, or the band could never be recorded as complete.
                            if not dry_run:
                                append_to_sidecar(sidecars[None], str(line_number))
                                sent_lines[None].add(line_number)
                                sent_types.add(None)
                            empty_band_count += 1
                            continue

                        # Refuse here, before any POST (and in a dry run too, so it shows up
                        # there first): PS would 400 the whole record for its blob size.
                        check_source_metadata_size(payload)

                        if dry_run:
                            print(json.dumps(payload, indent=2))
                            success_count += 1
                            continue

                        sidecar = sidecars[label_type]
                        mark = f"{line_number}?"
                        append_to_sidecar(sidecar, mark)
                        if corner_list and (label_type or file_types[0]) == NO_CURB_RAMP:
                            try:    # before the POST: whatever the reply, the corner is listed
                                corner_list.add([json_data], input_file.name, digest)
                            except Exception as e:
                                settle(sidecar, mark, landed)
                                sidecar_stop = (f"{where} was NOT sent, as it could not be added to "
                                                f"{corner_list.path}: {e}" + (
                                                    ". Free the disk, then re-run."
                                                    if isinstance(e, OSError) else ""))
                                break

                        # Send POST request. Saved: the mark becomes the line number. Certainly
                        # not saved: the mark goes. Anything else (also Ctrl-C): it stays, and
                        # the run stops.
                        outcome = "was not saved by the server"
                        try:
                            response = send_to_project_sidewalk(payload, endpoint_url, api_key)
                        except LiveLabelsConflict:
                            settle(sidecar, mark, landed)
                            raise
                        except Exception as e:
                            in_doubt = f"{where}: {e or type(e).__name__}"
                            break
                        # A band's pano holds base labels, and those alone can match the count
                        # sent (one base label, one band label). So in a band a 409 never
                        # proves that an earlier attempt landed.
                        band_conflict = (max_confidence is not None
                                         and getattr(response, 'status_code', None) == 409)
                        landed = response is not None and not band_conflict
                        if landed:
                            outcome = "WAS SENT and is live"
                        settle(sidecar, mark, landed)
                        if landed:   # settled: only now does the record count it
                            sent_lines[label_type].add(line_number)
                            sent_types.add(label_type)
                            success_count += 1

                        if band_conflict:
                            raise LiveLabelsConflict(
                                "PS already holds live AI labels of this type on this pano; "
                                "in a band that does not show the band's labels were saved")

                        if landed:   # a 409 that counts as sent is falsy
                            if getattr(response, 'status_code', None) == 409:
                                print(f"{where}: HTTP 409 after an unanswered attempt, naming "
                                      f"this pano, type and label count: taken as that "
                                      f"attempt having been saved. Counted as sent.")
                        else:
                            error_count += 1
                            print(f"{where}: Failed to send POST request")

                    except SidecarNotWritten as e:
                        path = sidecar_path if label_type is None else type_states[label_type][2]
                        sidecar_stop = (
                            f"{where} {outcome}, but {path} could not be written ({e}). Free the "
                            f"disk, make sure that file "
                            + (f"ends in a line holding only {line_number}, not '{line_number}?'"
                               if landed else "does not end in a line with a '?'")
                            + ", then re-run.")
                        break

                    except SourceMetadataTooLarge as e:
                        error_count += 1
                        print(f"{where}: REFUSED - {e}")

                    except LiveLabelsConflict as e:
                        error_count += 1
                        print(f"{where}: REFUSED - {e}")
                        if max_confidence is not None:
                            # A band adds labels to panos that already hold some, which PS
                            # refuses pano by pano (v11.19.0+). Going on would land it only on
                            # the panos that had none, and never complete.
                            band_stop = (
                                f"{where}: {e}. A band adds labels to panos that already have "
                                f"some, and PS has refused that since v11.19.0 "
                                f"(SidewalkWebpage#5382). Do not resend it with overwrite=true: "
                                f"that retires the pano's higher-confidence labels and leaves "
                                f"only the band. Lines already sent are in the sidecar.")
                            break

                    except Exception as e:
                        error_count += 1
                        print(f"{where}: Unexpected error - {e}")

                if band_stop or sidecar_stop or in_doubt:
                    break

    except OSError as e:
        read_stop = f"error opening or reading a file: {e}"   # the record is still due below
    except KeyboardInterrupt:
        interrupted = True
    if (interrupted and not dry_run) or in_doubt:
        # Every line that got a 200 is in the sidecar, at worst with its "?": name that one.
        sidecar_stop = in_doubt
        try:
            check_sidecars_settled()
        except (OSError, ValueError) as e:
            sidecar_stop = f"{in_doubt}. {e}" if in_doubt else str(e)

    # The record is derived from the sidecar and the file, not from this run's tallies, so
    # it is written after any run that landed something - complete, capped, or interrupted -
    # and a run where every POST failed must not create a record claiming an endpoint that
    # took nothing.
    record_written = False

    # Lines marked by hand, or sent by a run that was killed or could not write the record, are
    # in the sidecar only. They go into the record too, but only where it already names this
    # endpoint, and unless the override set aside a refusal (the lines may be another server's).
    # When that refusal asked whose the lines are, the override is the answer: `credit`.
    endpoint = canonical_endpoint(endpoint_url)
    behind = own_record_trusted and endpoint in (previous_record.get('endpoints') or {}) and any(
        len(lines) > recorded_line_count(previous_record, endpoint, band, t)
        for t, lines, _ in campaigns)
    if not dry_run and (sent_types or behind or credit):
        try:
            save_record()
            record_written = True
            for t, lines, path in campaigns:
                field = ("" if t is None and band is None else
                         f"types.{t}." if band is None else f"bands.{band}.") + "submitted_lines"
                if field not in credit:
                    continue
                own = len(lines) - int(credit[field].split()[-1])
                was = previous_record['endpoints'].get(endpoint) or {}
                # A band that ends moves the endpoint's threshold and label total as well.
                also = "" if band is None else (
                    f", its min_confidence to {was.get('min_confidence')} and its "
                    f"labels_submitted to {was.get('labels_submitted')}")
                print(f"Credited to {endpoint} on your word: {field} {credit[field]}. If that was "
                      f"wrong, undo it before the next run. In {path.name} keep only the line "
                      f"numbers that did go to {endpoint} (the last {own} are this run's own: keep "
                      f"those). In {record_path.name} set that server's {field} to how many you kept{also}. "
                      f"Do not move the sidecar aside: that can send live lines again.")
        except RecordNotWritten as e:
            print(e.text, end='')
            record_stop = (
                f"{record_path} could not be written ({e}). Before re-running: free the disk and "
                f"save the JSON printed above as that file, replacing any older one. Without it, "
                f"nothing says what is live on this server.")

    # Print summary.
    print("-" * 50)
    print("Interrupted." if interrupted else
          "Stopped." if gate_stop or band_stop or sidecar_stop or read_stop or record_stop else
          "Processing complete!")
    unit = "submissions (one per line and type)" if multi_type else "records"
    print(f"Successfully processed:        {success_count} {unit}")
    print(f"Skipped (already submitted):   {skipped_count} records")
    print(f"Errors encountered:            {error_count} {unit}")
    if max_confidence is None:
        floor = (min_confidence if min_confidence is not None else
                 ", ".join(f"{t} {c:g}" for t, (_, c, _) in type_states.items()))
        print(f"Detections below --min-confidence {floor} (not submitted): {filtered_detections}")
        if held_detections:
            print(f"Detections marked '{HOLD_KEY}' in the file (not submitted): {held_detections}")
    else:
        print(f"Band [{min_confidence}, {max_confidence}): detections outside it (not submitted): "
              f"{filtered_detections}; records with nothing in the band (not POSTed, marked "
              f"done): {empty_band_count}")
        if band_refusal:   # again here: the payloads have scrolled the first one away
            print(f"NOTE (dry run, band): a real run would REFUSE this band: {band_refusal}")
    if gated_detections:
        # Only for a file with a gated type, so an ungated (CurbRamp) run prints as before.
        print("Held back by the range gate (issue #192; kept in the file, not submitted): "
              + ", ".join(f"{t} {n} (shallower than {gates[t]:g} deg below the horizon)"
                          for t, n in gated_detections.items()))
    if send_gated:
        # Only when a send gate was applied, so every other run prints as before.
        print("Held back by the send gate (crosswalk_gate.py; kept in the file, not submitted): "
              + ", ".join(f"{t} {n} ({send_gates[t].path.name})" for t, n in send_gated.items()))
    if record_written:
        print(f"Submission record:             {record_path.name}")
    if corner_list and corner_list.added:
        print(f"Sent corners:                  {corner_list.added} added to {corner_list.path}: "
              f"commit and push it, or another machine may send them again")
    if limit_reached:
        where_recorded = (sidecar_path.name if not multi_type else
                          ", ".join(path.name for _, _, path in type_states.values()))
        print(f"Stopped at --limit {limit}. "
              + ("Dry run — nothing was recorded, so a re-run starts from this same line."
                 if dry_run else
                 f"Re-run to continue from here ({where_recorded} records what already landed)."))
    stops = [s for s in (gate_stop, band_stop, sidecar_stop, read_stop, record_stop) if s]
    if stops:
        raise ValueError("stopped: " + " ALSO: ".join(stops))
    if interrupted:
        raise SystemExit(130)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit a main.py JSONL file of AI label predictions to a Project Sidewalk endpoint."
    )
    parser.add_argument(
        "jsonl_file",
        help="Path to the JSONL file produced by main.py."
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT_URL,
        help=f"Project Sidewalk ingest endpoint URL (default: {DEFAULT_ENDPOINT_URL})."
    )
    parser.add_argument(
        "--api-key-env",
        default="PS_INTERNAL_API_KEY",
        help="Name of the environment variable holding Project Sidewalk's internal API key "
             "(matches Project Sidewalk's INTERNAL_API_KEY), read from the environment or a "
             "gitignored ./.env. If the variable is unset, no auth header is sent (works "
             "against a deployment that doesn't require it yet). When a key IS set, a remote "
             "--endpoint must be https:// or the run is refused."
    )
    parser.add_argument(
        "--limit", type=int, metavar="N",
        help="Handle at most N records this run, then stop. Already-submitted lines don't "
             "count, so repeated capped runs walk the file — use it to send a handful and "
             "inspect them in Project Sidewalk before committing to the whole city. In band "
             "mode a record with nothing in the band is handled without a POST and still "
             "counts, so N caps lines advanced, not labels sent."
    )
    parser.add_argument(
        "--ignore-submission-guard",
        action="store_true",
        help="Submit even when the submission record disagrees with the resume sidecar - a "
             "changed input file, a sidecar accounting for fewer lines than were already "
             "sent to this endpoint, a sidecar whose lines went to a different endpoint, or "
             "an unreadable record (which is then replaced). Only for a case you have checked "
             "by hand: the guard is what stops a lost sidecar from re-POSTing a whole city "
             "and duplicating its labels."
    )
    parser.add_argument(
        "--ignore-position-check",
        action="store_true",
        help="Submit a Mapillary file whose pano-position check (position_check.json beside "
             "it) is missing, stale or flagged. Only for a case you have checked by hand: the "
             "check is what stops a run whose SfM positions drifted off the street "
             "(SidewalkWebpage#5361) from placing every label metres off."
    )
    parser.add_argument(
        "--reposition-live-city",
        action="store_true",
        help="Submit a file whose panos sit at other coordinates than where the newest "
             "campaign on this endpoint (any <file>.submission.json in this directory, this "
             "file's own included) put the same panos. PS places a label once, at insert, so "
             "this duplicates live labels unless they are retired (soft-deleted) in the "
             "database first; PS has no API route for that, so it is a database step. Use it "
             "only for a whole-city repositioning decided on purpose (issue #62), never to get "
             "a file through; the reason is written into the submission record."
    )
    parser.add_argument(
        "--allow-mixed-decode", action="store_true",
        help="Submit a file that mixes argmax and gaussian peak decodes, or whose decode "
             "differs from campaigns already recorded in the same run directory (issue #111). "
             "A frame change for the city's live labels; recorded in the submission record."
    )
    parser.add_argument(
        "--allow-mixed-border", action="store_true",
        help="Submit a file that mixes peak border rules (exclude / keep / wrap), or whose rule "
             "differs from campaigns already recorded in the same run directory (issue #130). "
             "Adds or omits seam-band labels relative to the city's live ones; recorded in the "
             "submission record."
    )
    parser.add_argument(
        "--allow-mixed-precision", action="store_true",
        help="Submit a file that mixes 32-bit and half-precision detections, or whose precision "
             "differs from the city's campaigns already recorded (docs/half-precision.md); "
             "recorded in the submission record."
    )
    parser.add_argument(
        "--no-crosswalk-gate", action="store_true",
        help="Send Crosswalk labels WITHOUT the send gate. By default a Crosswalk send needs "
             "crosswalk_gate.json (or <stem>.crosswalk_gate.json) built for this exact file by "
             "scripts/build_crosswalk_gate.py, and keeps only the labels it keeps; a missing, "
             "stale or other-rule gate refuses the run. Use it to finish a campaign that was "
             "sent before the gate existed (Juneau); the override is written into the "
             "submission record, and a campaign cannot switch between gated and ungated."
    )
    parser.add_argument(
        "--one-per-crossing", action="store_true",
        help="Send one Crosswalk label per crosswalk (issue #210): only the detections picked in "
             "crosswalk_grouped_gate.json, which scripts/crosswalk_grouping.py builds from the "
             "Crosswalk gate. For towns with no Crosswalk labels yet: labels sent from elsewhere, "
             "with no record or sidecar here, are not seen. A campaign cannot switch between "
             "grouped and ungrouped, not even with --ignore-submission-guard. Not for a send yet: "
             "the Los Angeles test is undecided (docs/crosswalk-send-gate.md)."
    )
    parser.add_argument(
        "--drop-ungated", action="store_true",
        help="Send through a Crosswalk gate that lists panos it could not judge (no pixels "
             "after the build step's retries), dropping those panos' Crosswalk labels. Without "
             "it such a gate refuses the send: rebuild the gate first to retry the fetches. PS "
             "is insert-only, so a dropped label on a sent line is not sent later. The flag, "
             "the label count and the pano ids are written into the submission record."
    )
    parser.add_argument(
        "--allow-store-file",
        action="store_true",
        help="Submit a file rebuilt from the Project Sidewalk pano store "
             "(scripts/detect_from_store.py: records with source_detail \"ps_store\", or a run "
             "manifest with a `pixels` block). Its labels are the city's live ones, so sending "
             "it duplicates them and PS cannot retire the copies (SidewalkWebpage#5382). "
             "Only needed for a file with CurbRamp labels: one of other types only passes."
    )
    parser.add_argument(
        "--prefix-digest", type=int, metavar="N",
        help="Print the sha256 and byte length of the file's first N non-blank lines, then "
             "exit without submitting anything. Use it to migrate a submission record written "
             "before the record carried a byte length: run it with the record's total_lines, "
             "and if the sha256 matches the record's, the already-submitted region is intact - "
             "add the printed length to the record as \"total_bytes\" and a later gap-fill "
             "append resumes under the normal guard. A record describes a whole file, so if "
             "that file ended with blank line(s) its digest covers them: a second pair is then "
             "printed that includes the blank tail. Use whichever sha256 the record holds."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print transformed payloads instead of POSTing them; no progress is recorded."
    )
    parser.add_argument(
        "--min-confidence", type=float, default=None,
        help="Minimum detection confidence submitted as a label (default: the label type's "
             f"operational threshold, {OPERATIONAL_CONFIDENCE} for CurbRamp, "
             f"{spec_for('Crosswalk').operational_confidence} for Crosswalk). results.jsonl "
             "stores candidate peaks down to a lower storage floor for multi-view fusion; "
             "records whose detections all fall below this still submit as 'checked, nothing "
             "found'. On a file holding several label types (issue #168) each type defaults "
             "to its own threshold, and a value given here applies to every type."
    )
    parser.add_argument(
        "--max-confidence", type=float, default=None,
        help="Submit only the BAND --min-confidence <= confidence < this value, on top of a "
             "campaign already complete at exactly this threshold (issue #20: the operating "
             "point moved from 0.55 to 0.30). REFUSED unless --allow-band-old-server: Project "
             "Sidewalk v11.19.0 and later reject panos that already hold live AI labels of the "
             "type. --dry-run still prints the plan. Records with "
             "nothing in the band are not POSTed. Progress lives in "
             "<file>.band-<min>-<max>.submitted; the record gains a `bands` entry per endpoint."
    )
    parser.add_argument(
        "--allow-band-old-server", action="store_true",
        help="Send a --max-confidence band to a server you have confirmed is older than "
             "v11.19.0. A newer one answers 409 for every pano that already holds live AI "
             "labels of the type (SidewalkWebpage#5382), so the band would insert labels only "
             "on panos without any and stop there, incomplete. Every other band guard still "
             "applies; the override is written into the submission record."
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")
    if (args.max_confidence is not None and args.min_confidence is not None
            and not args.min_confidence < args.max_confidence):
        parser.error(f"--min-confidence {args.min_confidence} must be below --max-confidence "
                     f"{args.max_confidence}.")

    if args.prefix_digest is not None:
        if args.prefix_digest < 1:
            parser.error("--prefix-digest must be at least 1.")
        if not Path(args.jsonl_file).exists():
            raise SystemExit(f"Error: File '{args.jsonl_file}' does not exist.")
        digest, size, blank_digest, blank_size = hash_through_lines(
            Path(args.jsonl_file), args.prefix_digest)
        if digest is None:
            raise SystemExit(f"Error: {args.jsonl_file} holds fewer than {args.prefix_digest} "
                             f"non-blank line(s).")
        print(f"sha256      {digest}")
        print(f"total_bytes {size}")
        if blank_digest is not None:
            print(f"...or, if the file as recorded ended with the blank line(s) that follow "
                  f"line {args.prefix_digest}:")
            print(f"sha256      {blank_digest}")
            print(f"total_bytes {blank_size}")
        return

    api_key = os.environ.get(args.api_key_env)
    try:
        process_jsonl_file(args.jsonl_file, args.endpoint, api_key, args.dry_run,
                           args.min_confidence, args.limit, args.ignore_submission_guard,
                           args.ignore_position_check, args.max_confidence,
                           args.reposition_live_city, args.allow_store_file,
                           args.allow_mixed_decode, args.allow_mixed_border,
                           args.no_crosswalk_gate, args.drop_ungated,
                           args.allow_band_old_server, args.allow_mixed_precision,
                           args.one_per_crossing)
    except ValueError as e:
        raise SystemExit(f"Error: {e}")


if __name__ == "__main__":
    main()
