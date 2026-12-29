"""One curb-ramp model per Project Sidewalk server (RampNet#107; docs/dinov3-curb-ramp.md).

Several detectors find curb ramps: the released model (CurbRamp, .30) and DINOv3 seed 1
(CurbRampDINOv3, .35, new Mapillary and Panoramax towns only). The server is insert-only, so
labels of two of them on one city would double its ramps for good. send_to_ps.py asks
check_curb_ramp_model before every send. It has no override: a refusal here means the wrong file,
the wrong server, or a town nobody has listed yet.

The rule is one table, host -> model, and every host not in it takes the released model. Any
curb-ramp model that is not the released one, known today or not, is held to it.
"""
import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

from detectors import registry

#: {hostname: registry key} for the servers whose curb ramps come from another model than the
#: released one, e.g. {'sidewalk-town.cs.washington.edu': registry.CURB_RAMP_DINOV3}. Lower case,
#: no scheme, port or trailing dot (check_hosts refuses anything else). The table, not the
#: submission records, is the authority, because records are incomplete: a clone or another
#: machine holds only some of them. Add a new town's host (and its -test host) in a reviewed
#: commit before its first send, after checking that the server holds no curb ramps from the
#: released model. A bare IP address or a DNS alias of a listed host is a different name and is
#: not recognised: always send to the listed name.
#: A malformed entry stops every curb-ramp send from this checkout, to every host, the released
#: model's included. That is on purpose: a stopped send is fixed by a one-line commit, and a
#: released-model label in a listed town cannot be taken back. The tests check the format, so run
#: them on the commit that adds a town.
CURB_RAMP_MODEL_HOSTS = {}


#: This checkout's runs/, read whatever path the file is given by.
CHECKOUT_RUNS = Path(__file__).resolve().parent / 'runs'


def curb_ramp_detectors(label_types):
    """The curb-ramp detectors among these registry keys, sorted.

        >>> curb_ramp_detectors(['Crosswalk', 'CurbRampDINOv3'])
        ['CurbRampDINOv3']
    """
    return sorted(t for t in set(label_types) if registry.ps_label_type(t) == registry.CURB_RAMP)


def host_of(url):
    """The server a URL names, in the one form CURB_RAMP_MODEL_HOSTS uses.

        >>> host_of('https://Town.org.:443/ai/submitLabelsOnPano')
        'town.org'
    """
    return (urlparse(url).hostname or '').rstrip('.')


def check_hosts(hosts):
    """Raise ValueError unless every entry is a plain host name -> a non-released curb-ramp model:
    an entry that can never match would let the released model into the town it names."""
    if not isinstance(hosts, dict):
        raise ValueError(f'CURB_RAMP_MODEL_HOSTS must be a dict of host: model, not {hosts!r}')
    for host, model in hosts.items():
        if not re.fullmatch(r'[a-z0-9-]+(\.[a-z0-9-]+)*', str(host)) or not isinstance(host, str) \
                or model not in registry.other_curb_ramp_types(registry.SPECS):
            raise ValueError(f'CURB_RAMP_MODEL_HOSTS entry {host!r}: {model!r} must be a lower-case '
                             f'host name (no scheme, port or trailing dot) and a curb-ramp model '
                             f'other than {registry.CURB_RAMP}')


def check_curb_ramp_model(input_file, endpoint_url, label_types, min_confidence, records,
                          hosts=None):
    """Raise ValueError, naming every reason, unless this file's curb ramps may go to this server.

    ``label_types`` are the file's; ``min_confidence`` is the --min-confidence flag or None;
    ``records`` is {name: submission record} of every campaign this machine knows, on any server,
    the file's own included (recorded_campaigns). ``hosts`` defaults to CURB_RAMP_MODEL_HOSTS. A file without curb ramps passes.
    """
    registry.check_one_detector_per_ps_type(label_types)
    models = curb_ramp_detectors(label_types)
    if not models:
        return
    hosts = CURB_RAMP_MODEL_HOSTS if hosts is None else hosts
    check_hosts(hosts)
    model, host, problems = models[0], host_of(endpoint_url), []
    takes = hosts.get(host, registry.CURB_RAMP)
    if model != takes:
        problems.append(f"{input_file} holds {model} curb ramps, but {host} takes {takes} "
                        f"(curb_ramp_model_guard.CURB_RAMP_MODEL_HOSTS; "
                        f"docs/dinov3-curb-ramp.md)")
    for name, record in sorted(records.items()):
        try:
            sent = curb_ramp_detectors(record_types_sent(
                name, record, endpoint_url, strict=model != registry.CURB_RAMP))
        except ValueError as e:
            problems.append(str(e))
            continue
        others = [t for t in sent if t != model]
        if others:
            problems.append(f"{name} records {others[0]} curb ramps already sent to {host}, and "
                            f"{input_file} holds {model}: they would double its ramps for good")
    if model != registry.CURB_RAMP:
        spec = registry.spec_for(model)
        if min_confidence is not None and min_confidence != spec.operational_confidence:
            problems.append(f"--min-confidence {min_confidence}: {model} is sent at "
                            f"{spec.operational_confidence} only, the cut-off chosen for that "
                            f"weights file; leave the flag out")
        problems += pano_problem(input_file, model, spec.sources)
    if problems:
        raise ValueError('. '.join(problems) + '.')


def pano_problem(input_file, model, sources):
    """[why] for the first line whose imagery the model may not label, else []."""
    with open(input_file, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            pano = record.get('pano') if isinstance(record, dict) else None
            if not pano or not isinstance(pano, dict):
                return [f'line {n} has no pano']
            if sources is not None and pano.get('source') not in sources:
                return [f"line {n} is a {pano.get('source')!r} pano; {model} labels only "
                        f"{' and '.join(sources)} imagery"]
    return []


def paths_to(file):
    """Every absolute path the OS passes through on its way to ``file``: the path as given, then
    with one symlink followed at a time, to the real one. So a runs/ folder on any side of a
    symlinked run folder, runs/ or file is on one of them. A `..` is tried on both sides of a
    symlink, though the OS takes only the target's: a path too many can only refuse more."""
    cwd = os.getcwd()               # the real folder; $PWD may say how the shell entered it
    shell = os.environ.get('PWD', '')
    starts = [cwd] + ([shell] if os.path.isabs(shell) and os.path.isdir(shell)
                      and os.path.samefile(shell, cwd) else [])
    todo, found = [os.path.join(start, file) for start in starts] + [os.path.realpath(file)], set()
    while todo:
        path = Path(todo.pop())
        if path in found or not path.exists():
            continue
        found.add(path)
        at = Path(path.anchor)
        for i, part in enumerate(path.parts[1:], 2):
            rest = path.parts[i:]
            if part == '..':
                todo.append(at.parent.joinpath(*rest))
                break
            if (at / part).is_symlink():
                todo.append(at.joinpath(os.readlink(at / part), *rest))
            at = at / part
    return found


def identity(path):
    """What makes two paths the same file: `RUNS/x` and `runs/x` are one on a macOS disk. The real
    path where the disk has no inode numbers (0 for every file), or there is no such file."""
    try:
        at = os.stat(path)
        if at.st_ino:
            return at.st_dev, at.st_ino
    except OSError:
        pass
    return os.path.realpath(path)


def files_near(input_file, suffix):
    """Every file whose name ends in ``suffix`` that is beside this file or under a runs/ folder it
    is reached through (paths_to), this checkout's or the current folder's, once each. A folder
    that cannot be listed is returned too: what it holds is unknown."""
    paths = paths_to(input_file)
    roots = {CHECKOUT_RUNS, Path.cwd() / 'runs'}
    for path in paths:
        roots.update([p for p in path.parents if p.name.casefold() == 'runs'][:1])   # the nearest
    found = {p for path in paths for p in path.parent.glob(f'*{suffix}')}
    seen = set()
    for root in filter(Path.is_dir, roots):
        for folder, below, names in os.walk(root, followlinks=True,
                                            onerror=lambda e: found.add(Path(e.filename))):
            if (real := identity(folder)) in seen:
                below.clear()
                continue
            seen.add(real)
            found.update(Path(folder, n) for n in names if n.endswith(suffix))
    return sorted({identity(p): p for p in sorted(found)}.values())


def recorded_campaigns(input_file):
    """{path: submission record, or None if it cannot be read} of every OTHER campaign, to any
    server, in files_near this file. A record too many can only refuse more, since
    record_types_sent matches on host. Not send_to_ps.campaign_records, which matches siblings
    on the whole URL and only under the runs/ folders the file is reached through.
    """
    own, out = identity(f'{input_file}.submission.json'), {}
    for path in files_near(input_file, '.submission.json'):
        if identity(path) == own:
            continue
        try:
            out[str(path)] = json.loads(path.read_text(encoding='utf-8'))
        except (ValueError, OSError):
            out[str(path)] = None
    return out


def record_types_sent(name, record, endpoint_url, strict):
    """The detectors a submission record names for this server (matched on host): the file's
    `label_types` and the entry's per-type campaigns together, else CurbRamp (a legacy record).
    Taking both can only refuse more.

    ``strict`` (every model but the released one): a record that cannot be read, in any part,
    raises ValueError, because nothing says what it sent or where. Otherwise the parts that
    cannot be read are passed over, so a released-model send goes on as it always did; the host
    table still holds for it. A type this checkout does not know raises either way.
    """
    types, damaged = set(), []

    def part(value, kind):
        if value is not None and not isinstance(value, kind):
            damaged.append(value)
        return value if isinstance(value, kind) else kind()
    if not isinstance(record, dict) or 'endpoints' not in record:
        damaged.append(record)
    record = part(record, dict)
    named = {str(t) for t in part(record.get('label_types'), list)}
    for url, state in part(record.get('endpoints'), dict).items():
        try:
            host = host_of(url)
        except ValueError:
            host = ''
        if not host or not isinstance(state, dict):
            damaged.append(url)
            continue
        campaigns = set(part(state.get('types'), dict))
        if host == host_of(endpoint_url):
            types |= named | campaigns or {registry.CURB_RAMP}
    if damaged and strict:
        raise ValueError(f'{name} is not a readable submission record, so what it sent is unknown')
    unknown = sorted(types - set(registry.SPECS))
    if unknown:
        raise ValueError(f'{name} records label type {unknown[0]!r}, which this checkout does not '
                         f'know: it is out of date, so update it before sending')
    return types
