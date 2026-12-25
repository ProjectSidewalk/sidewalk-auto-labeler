"""One curb-ramp model per Project Sidewalk server (RampNet#107; docs/dinov3-curb-ramp.md).

Two detectors find curb ramps: the released model (CurbRamp, .30) and DINOv3 seed 1
(CurbRampDINOv3, .35, new Mapillary and Panoramax towns only). The server is insert-only, so
labels of both on one city would double its ramps for good. send_to_ps.py asks
check_curb_ramp_model before every send. It has no override: a refusal here means the wrong file,
the wrong server, or a town nobody has listed yet.
"""
import json
from urllib.parse import urlparse

from detectors import registry

#: Hostnames (lower case, no scheme or port) of the servers whose curb ramps come from
#: CurbRampDINOv3. Default deny: a DINOv3 file is sent only to a host listed here, and a
#: released-model file never is. The list, not the submission records, is the authority, because
#: records are incomplete: a clone or another machine holds only some of them. Add a new town's
#: host (and its -test host) in a reviewed commit before its first send, after checking that the
#: server holds no curb ramps from the released model.
DINOV3_HOSTS = ()


def curb_ramp_detectors(label_types):
    """The curb-ramp detectors among these registry keys, sorted.

        >>> curb_ramp_detectors(['Crosswalk', 'CurbRampDINOv3'])
        ['CurbRampDINOv3']
    """
    return sorted(t for t in set(label_types) if registry.ps_label_type(t) == registry.CURB_RAMP)


def check_curb_ramp_model(input_file, endpoint_url, label_types, min_confidence, records,
                          hosts=None):
    """Raise ValueError unless this file's curb ramps may go to this server.

    ``label_types`` are the file's; ``min_confidence`` is the --min-confidence flag or None;
    ``records`` is {name: submission record} of every campaign known on this server, the file's
    own included. ``hosts`` defaults to DINOV3_HOSTS. A file without curb ramps passes.
    """
    registry.check_one_detector_per_ps_type(label_types)
    models = curb_ramp_detectors(label_types)
    if not models:
        return
    model, host = models[0], (urlparse(endpoint_url).hostname or '').lower()
    dinov3 = model == registry.CURB_RAMP_DINOV3
    if dinov3:
        spec = registry.spec_for(model)
        if min_confidence is not None and min_confidence != spec.operational_confidence:
            raise ValueError(
                f"--min-confidence {min_confidence}: {model} is sent at "
                f"{spec.operational_confidence} only, the cut-off chosen for that weights file. "
                f"Leave the flag out.")
        with open(input_file, encoding='utf-8') as f:
            for n, line in enumerate(f, 1):
                source = json.loads(line)['pano'].get('source') if line.strip() else None
                if line.strip() and source not in spec.sources:
                    raise ValueError(f"line {n} is a {source!r} pano; {model} labels only "
                                     f"{' and '.join(spec.sources)} imagery")
    if dinov3 != (host in (DINOV3_HOSTS if hosts is None else hosts)):
        raise ValueError(
            f"{input_file} holds {model} curb ramps, but {host} is "
            f"{'not ' if dinov3 else ''}listed in curb_ramp_model_guard.DINOV3_HOSTS. One server "
            f"takes one curb-ramp model: {registry.CURB_RAMP_DINOV3} on listed hosts, the released "
            f"model everywhere else (docs/dinov3-curb-ramp.md).")
    for name, record in sorted(records.items()):
        others = [t for t in curb_ramp_detectors(record_types_sent(record, endpoint_url))
                  if t != model]
        if others:
            raise ValueError(f"{name} records {others[0]} curb ramps already sent to {host}; "
                             f"{input_file} holds {model}. They would double its ramps for good.")


def record_types_sent(record, endpoint_url):
    """The detectors a submission record says sent anything to this server (matched on host)."""
    host, types = (urlparse(endpoint_url).hostname or '').lower(), set()
    for url, state in (record.get('endpoints') or {}).items():
        if (urlparse(url).hostname or '').lower() == host:
            types |= set((state or {}).get('types') or record.get('label_types')
                         or [registry.CURB_RAMP])
    return types
