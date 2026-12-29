"""The missing-ramp corners already sent to each Project Sidewalk server (#169).

One list per server, ``<server>.jsonl``, in one folder per machine: ``runs/_sent_corners/`` of the
MAIN checkout, whichever worktree the command runs in. It is tracked in git: commit and push it after
every send. To keep the list of some work elsewhere, set ``SENT_CORNERS_DIR`` to a folder of another
repository, for every command of that work.

``send_to_ps.py`` writes a row per corner BEFORE it posts the label, and no reply takes a row out, so a
label that may be live is always in the list. ``scripts/corner_labels.py export`` leaves out whatever its
server's list holds, and ``send_to_ps.py`` refuses a file with a corner or a panorama that went out from
another file. The same file may be sent again: that is how a failed send is finished.

A row: ``corner`` (id), ``lat`` and ``lng`` (of the label), ``pano_id``, ``sent_at`` (UTC, null if not
known), ``results`` and ``results_sha256`` (the file). A row may be deleted by hand only after looking
on the server that the label is not there.

A server is its host name (and port, if unusual). Two names of one server are two lists: use one name.
"""
import hashlib
import json
import math
import os
import subprocess
from bisect import bisect_left, bisect_right
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

import geo
from detectors.registry import HOLD_KEY, NO_CURB_RAMP, detections_of_type, record_types

load_dotenv()       # as send_to_ps.py does, so that every command sees the same setting
SETTING = 'SENT_CORNERS_DIR'
#: One Vancouver corner placed from two photos lands 0.5 m apart (median; 345 pairs, 4.8 m at most). The
#: closest two different corners among 363 placed labels are 9.8 m apart.
SAME_PLACE_M = 5.0


class SentListError(ValueError):
    """A list that cannot be read or found, or labels that may not be sent or listed."""


def folder():
    """The folder of the lists: SENT_CORNERS_DIR, else runs/_sent_corners of the main checkout."""
    named = os.environ.get(SETTING)
    if named:
        if not Path(named).expanduser().is_absolute():
            raise SentListError(f'{SETTING}={named}: give the full path')
        return Path(named).expanduser()
    try:
        common = Path(subprocess.run(
            ['git', '-C', str(Path(__file__).resolve().parent), 'rev-parse', '--path-format=absolute',
             '--git-common-dir'], check=True, capture_output=True, text=True, timeout=30).stdout.strip())
    except (OSError, subprocess.SubprocessError) as e:
        raise SentListError(f'git does not say where the main checkout is, so the lists of sent corners '
                            f'are not found; set {SETTING} ({e})') from None
    return common.parent / 'runs' / '_sent_corners'


def git_keeps(path):
    """Whether git would track this file: it is in a repository, and no .gitignore covers it."""
    at = next(p for p in Path(path).parents if p.is_dir())
    return subprocess.run(['git', '-C', str(at), 'check-ignore', '-q', str(path)],
                          capture_output=True, timeout=30).returncode == 1  # 0: ignored; 128: no repository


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
    return folder() / f"{name.replace(':', '_')}.jsonl"


def has_place(label):
    return all(type(label[k]) in (int, float) and math.isfinite(label[k]) for k in ('lat', 'lng'))


def is_whole(row):
    """Whether a row says all that it must. A label from before placement has null for lat and lng."""
    return (all(row[k] and isinstance(row[k], str) for k in ('corner', 'pano_id', 'results', 'results_sha256'))
            and (has_place(row) or row['lat'] is row['lng'] is None))


def read(path):
    """The rows of a list, [] when there is none. SentListError on any line that is not a whole row."""
    if not path.exists():
        return []
    rows = []
    for n, line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        try:
            row = json.loads(line)
            if not line.endswith(b'\n') or not is_whole(row):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise SentListError(
                f'{path} line {n} is not a whole row, so what was sent to this server is not known. '
                f'Restore it from git. A last line cut short was never posted: delete it') from None
        rows.append(row)
    return rows


@contextmanager
def locked(path):
    """One process at a time writes a list. The lock goes with the process, however that ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix('.lock'), 'ab') as f:
        if os.name == 'nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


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
    lists = sorted(folder().glob('*.jsonl'))
    digest = hashlib.sha256(Path(results).read_bytes()).hexdigest() if lists else None
    return any(row['results_sha256'] == digest for path in lists for row in read(path))


def missing_ramps(record):
    """The detections of a results line that go out as NoCurbRamp labels."""
    if 'label_types' in record:
        return detections_of_type(record, NO_CURB_RAMP)
    # No label_types: the whole line goes out as its own type (send_to_ps.split_record).
    return record['detections'] if record_types(record) == [NO_CURB_RAMP] else []


def labels_of(record):
    """The first four fields of a row for each NoCurbRamp label a line sends; None for what the line
    does not say. A label held back (HOLD_KEY) is not sent."""
    out = []
    for d in missing_ramps(record):
        at = d.get('placement')
        at = at if isinstance(at, dict) else {}
        if HOLD_KEY not in d:
            out.append({'corner': d.get('corner'), 'lat': at.get('lat'), 'lng': at.get('lng'),
                        'pano_id': (record.get('pano') or {}).get('panorama_id')})
    return out


class Places:
    """Labels or rows, to be found again by where they are."""

    def __init__(self, labels):
        self.labels = sorted((x for x in labels if x['lat'] is not None), key=lambda x: x['lat'])
        self.lats = [x['lat'] for x in self.labels]

    def near(self, label):
        """[(metres, other)] of those within SAME_PLACE_M of a label, the nearest first."""
        if label['lat'] is None:
            return []
        band = 2 * SAME_PLACE_M / geo.METERS_PER_DEG_LAT
        some = self.labels[bisect_left(self.lats, label['lat'] - band):
                           bisect_right(self.lats, label['lat'] + band)]
        found = [(geo.haversine_m(label['lat'], label['lng'], x['lat'], x['lng']), x) for x in some]
        return sorted((f for f in found if f[0] <= SAME_PLACE_M), key=lambda f: f[0])


class SentCorners:
    """One server's list, as read now."""

    def __init__(self, endpoint):
        self.path = list_path(endpoint)
        self.server = self.path.stem
        self.rows = read(self.path)
        self.added = 0

    def already_sent(self, labels, but_from=None):
        """{corner id: (its row, None), or (the nearest row within SAME_PLACE_M, the metres)} for each
        label in the list. Rows of the file with the sha256 `but_from` do not count."""
        rows = [r for r in self.rows if r['results_sha256'] != but_from]
        ids, places, out = {r['corner']: r for r in rows}, Places(rows), {}
        for x in labels:
            if x['corner'] in ids:
                out[x['corner']] = ids[x['corner']], None
            elif near := places.near(x):
                out[x['corner']] = near[0][::-1]
        return out

    def refuse(self, labels, name, digest):
        """SentListError when these labels of a file may not go to this server."""
        bare = sum(not x['corner'] or not has_place(x) for x in labels)
        if bare:
            raise SentListError(f'{name} holds {bare} missing-ramp label(s) with no corner id or no '
                                f'position, so what was sent could not be listed. Export it again')
        seen, own = {}, Places(labels)
        for x in labels:
            twin = seen.get(x['corner']) or next(
                (y for _, y in own.near(x) if y['pano_id'] != x['pano_id']), None)
            if twin:
                raise SentListError(
                    f"{name} would send one corner twice: {twin['corner']} on pano {twin['pano_id']} and "
                    f"{x['corner']} on pano {x['pano_id']} are one corner, or within {SAME_PLACE_M:g} m of "
                    f"each other. Export it again")
            seen[x['corner']] = x
        found = self.already_sent(labels, but_from=digest)
        panos = {r['pano_id']: r for r in self.rows if r['results_sha256'] != digest}
        clash = [(x, *(found.get(x['corner']) or (panos.get(x['pano_id']), None))) for x in labels
                 if x['corner'] in found or x['pano_id'] in panos]
        if clash:
            x, row, apart = clash[0]
            raise SentListError(
                f"{len(clash)} corner(s) of {name}, or their panoramas, already went to {self.server} from "
                f"another file, e.g. {x['corner']} on pano {x['pano_id']}: {row['results']} sent {row['corner']}"
                f"{'' if apart is None else f' ({apart:.1f} m away)'} on pano {row['pano_id']}. "
                f"scripts/corner_labels.py export --endpoint leaves them out (the list: {self.path}). "
                f"No flag overrides this.")

    def check(self, input_file, digest):
        """Refuse (SentListError) a file with a label that may not go to this server."""
        labels = []
        with open(input_file, encoding='utf-8') as f:
            for line in f:
                try:
                    labels += labels_of(json.loads(line))
                except (ValueError, AttributeError, KeyError, TypeError):
                    continue  # reported per line by the send loop
        self.refuse(labels, input_file.name, digest)

    def add(self, records, name, digest, past=False):
        """List the labels of these lines, on disk when this returns. The list is read again first, so
        that a corner another send has listed since is refused (SentListError). `past`: they were sent
        before now, nobody knows when, and are listed whatever the list holds."""
        labels = [x for record in records for x in labels_of(record)]
        sent_at = None if past else datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        with locked(self.path):
            self.rows = read(self.path)
            if not past:
                self.refuse(labels, name, digest)
            known = {r['corner'] for r in self.rows if r['results_sha256'] == digest}
            rows = [{**x, 'sent_at': sent_at, 'results': name, 'results_sha256': digest}
                    for x in labels if x['corner'] not in known]
            for row in rows:
                if not is_whole(row):
                    raise SentListError(f'{name}: not a whole row, so nothing was listed: {json.dumps(row)}')
            if rows:
                append(self.path, rows)
                self.rows += rows
                self.added += len(rows)
