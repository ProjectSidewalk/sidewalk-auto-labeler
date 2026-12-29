"""The missing-ramp corners already sent to each Project Sidewalk server (#169).

One list per server, ``runs/_sent_corners/<server>.jsonl``, tracked in git: commit and push it after
every send. ``send_to_ps.py`` writes a row per corner BEFORE it posts the label, and no reply takes a
row out, so a label that may be live is always in the list. ``scripts/corner_labels.py export`` leaves
out whatever its server's list holds, and ``send_to_ps.py`` refuses a file with a corner that went out
from another file. The same file may be sent again: that is how a failed send is finished.

A row: ``corner`` (id), ``lat`` and ``lng`` (of the label), ``pano_id``, ``sent_at`` (UTC, null if not
known), ``results`` and ``results_sha256`` (the file). A row may be deleted by hand only after looking
on the server that the label is not there.

A server is its host name (and port, if unusual). Two names of one server are two lists: use one name.
"""
import hashlib
import json
import os
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import geo
from detectors.registry import NO_CURB_RAMP, detections_of_type, record_types

FOLDER = Path(__file__).resolve().parent / 'runs' / '_sent_corners'
#: A label this near a sent one is the same corner under another id (a rebuild can renumber corners).
#: No two of Vancouver's 3,070 label points are within 7.5 m; placing one moves it 1.4 m (median).
SAME_PLACE_M = 5.0


class SentListError(ValueError):
    """A list that cannot be read, or an endpoint that names no server."""


def list_path(endpoint):
    """The list of the server an endpoint URL names.

    >>> list_path('http://LOCALHOST:9000/ai/submitLabelsOnPano').name
    'localhost_9000.jsonl'
    """
    try:
        url = urlparse(endpoint)
        host, port = (url.hostname or '').rstrip('.'), url.port
    except ValueError:
        host = ''
    if not host:
        raise SentListError(f'{endpoint!r} is not a server address (https://<server>/...)')
    usual = {'http': 80, 'https': 443}.get(url.scheme)
    name = host if port in (None, usual) else f'{host}_{port}'
    return FOLDER / f"{name.replace(':', '_')}.jsonl"


def read(path):
    """The rows of a list, [] when there is none. SentListError on any line that is not a whole row."""
    if not path.exists():
        return []
    rows = []
    for n, line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        try:
            row = json.loads(line)
            row['lat'], row['lng'], row['results']
            if not line.endswith(b'\n') or not (row['corner'] and row['pano_id'] and row['results_sha256']):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise SentListError(
                f'{path} line {n} is not a whole row, so what was sent to this server is not known. '
                f'Restore it from git. A last line cut short was never posted: delete it') from None
        rows.append(row)
    return rows


def append(path, rows):
    """Add rows, on disk when this returns. On OSError the file is cut back to what it was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'ab', buffering=0) as f:
        start = f.seek(0, os.SEEK_END)
        try:
            data = ''.join(json.dumps(r) + '\n' for r in rows).encode()
            if f.write(data) != len(data):
                raise OSError('only part of the rows was written')
            os.fsync(f.fileno())
        except OSError:
            with suppress(OSError):
                f.truncate(start)
            raise


def was_listed(results):
    """Whether any server's list names this results file, by its content."""
    lists = sorted(FOLDER.glob('*.jsonl'))
    digest = hashlib.sha256(Path(results).read_bytes()).hexdigest() if lists else None
    return any(row['results_sha256'] == digest for path in lists for row in read(path))


def missing_ramps(record):
    """The detections of a results line that go out as NoCurbRamp labels."""
    if 'label_types' in record:
        return detections_of_type(record, NO_CURB_RAMP)
    # No label_types: the whole line goes out as its own type (send_to_ps.split_record).
    return record['detections'] if record_types(record) == [NO_CURB_RAMP] else []


def corners_of(record):
    """[(corner id, lat, lng)] of a line's NoCurbRamp labels; None for what a label does not say."""
    out = []
    for d in missing_ramps(record):
        at = d.get('placement') or {}
        out.append((d.get('corner'), at.get('lat'), at.get('lng')))
    return out


class SentCorners:
    """One server's list, as read now."""

    def __init__(self, endpoint):
        self.path = list_path(endpoint)
        self.server = self.path.stem
        self.rows = read(self.path)
        self.added = 0

    def already_sent(self, corners, but_from=None):
        """{corner id: the id it was sent under} for each (id, lat, lng) in the list, by id or by a
        label within SAME_PLACE_M. Rows of the file with the sha256 `but_from` do not count."""
        rows = [r for r in self.rows if r['results_sha256'] != but_from] if but_from else self.rows
        ids = {r['corner'] for r in rows}
        placed = [r for r in rows if r['lat'] is not None]
        frame = geo.LocalFrame(placed[0]['lat'], placed[0]['lng']) if placed else None
        grid = geo.GridIndex(SAME_PLACE_M)
        for r in placed:
            e, n = frame.to_enu(r['lat'], r['lng'])
            grid.add(e, n, (e, n, r['corner']))
        out = {}
        for key, lat, lng in corners:
            if key in ids:
                out[key] = key
            elif placed and lat is not None:
                e, n = frame.to_enu(lat, lng)
                near = [k for a, b, k in grid.near(e, n) if (e - a) ** 2 + (n - b) ** 2 <= SAME_PLACE_M ** 2]
                if near:
                    out[key] = near[0]
        return out

    def check(self, input_file, digest):
        """Refuse (SentListError) a file with a missing-ramp label that cannot be listed, or whose
        corner went to this server from another file."""
        corners = []
        with open(input_file, encoding='utf-8') as f:
            for line in f:
                try:
                    corners += corners_of(json.loads(line))
                except (ValueError, AttributeError, KeyError, TypeError):
                    continue  # reported per line by the send loop
        bare = sum(not key or lat is None or lng is None for key, lat, lng in corners)
        if bare:
            raise SentListError(f'{input_file.name} holds {bare} missing-ramp label(s) with no corner id or '
                                f'no position, so what was sent could not be listed. Export it again')
        found = self.already_sent(corners, but_from=digest)
        if found:
            key, sent_as = next(iter(found.items()))
            row = next(r for r in self.rows if r['corner'] == sent_as and r['results_sha256'] != digest)
            raise SentListError(
                f"{len(found)} corner(s) of {input_file.name} already went to {self.server} from another "
                f"file, e.g. {key}, sent as {sent_as} from {row['results']} on pano {row['pano_id']}, so "
                f"they would be live twice. scripts/corner_labels.py export --endpoint leaves them out "
                f"(the list: {self.path}). No flag overrides this.")

    def add(self, record, results_name, digest, sent_at='now'):
        """List a line's missing-ramp labels, on disk when this returns. A corner this file already
        listed is not listed again."""
        if sent_at == 'now':
            sent_at = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        known = {r['corner'] for r in self.rows if r['results_sha256'] == digest}
        rows = [{'corner': key, 'lat': lat, 'lng': lng, 'pano_id': record['pano']['panorama_id'],
                 'sent_at': sent_at, 'results': results_name, 'results_sha256': digest}
                for key, lat, lng in corners_of(record) if key not in known]
        if rows:
            append(self.path, rows)
            self.rows += rows
            self.added += len(rows)
