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
            sent = curb_ramp_detectors(record_types_sent(name, record, endpoint_url))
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


def recorded_campaigns(input_file, label_types):
    """{name: submission record} of every OTHER campaign beside this file or in a sibling
    `runs/*/`, whatever server it went to: record_types_sent matches them on host. Not
    send_to_ps.campaign_records, which matches siblings on the whole URL, so `https://host:443/`
    or `http://host/` would hide a campaign on the same server.

    A record that cannot be read is passed on as one, so check_curb_ramp_model refuses. Only a
    released-model file skips it, as every other guard does (send_to_ps warns); the host table
    still holds for it.
    """
    folder, out = Path(input_file).parent.resolve(), {}
    paths = {p: p.name for p in folder.glob('*.submission.json')}
    if folder.parent.name == 'runs':
        paths.update({p: f'{p.parent.name}/{p.name}'
                      for p in folder.parent.glob('*/*.submission.json') if p.parent != folder})
    paths.pop(folder / f'{Path(input_file).name}.submission.json', None)
    for path, name in paths.items():
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
        except (ValueError, OSError):
            record = None
        if isinstance(record, dict) and isinstance(record.get('endpoints'), dict):
            out[name] = record
        elif registry.other_curb_ramp_types(label_types):
            out[name] = {'endpoints': 'unreadable'}
    return out


def record_types_sent(name, record, endpoint_url):
    """The detectors a submission record names for this server (matched on host): the file's
    `label_types` and the entry's per-type campaigns together, else CurbRamp (a legacy record).
    Taking both can only refuse more. Raises ValueError, naming the record, when it cannot be
    read or names a type this checkout does not know."""
    types, endpoints = set(), record.get('endpoints') or {}
    if not (isinstance(endpoints, dict) and isinstance(record.get('label_types') or [], list)
            and all(isinstance(s, dict) and isinstance(s.get('types') or {}, dict)
                    for s in endpoints.values())):
        raise ValueError(f'{name} is not a readable submission record, so what it sent is unknown')
    for url, state in endpoints.items():
        if host_of(url) == host_of(endpoint_url):
            types |= (set(record.get('label_types') or ()) | set(state.get('types') or ())
                      or {registry.CURB_RAMP})
    unknown = sorted(types - set(registry.SPECS))
    if unknown:
        raise ValueError(f'{name} records label type {unknown[0]!r}, which this checkout does not '
                         f'know: it is out of date, so update it before sending')
    return types
