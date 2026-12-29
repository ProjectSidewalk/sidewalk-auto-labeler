"""Provenance of detectors loaded from a local checkpoint file, not the Hugging Face hub.

CurbRamp's weights come from the hub, and its provenance is the hub revision SHA
(detectors.KNOWN_REVISIONS). A detector that is not published anywhere -- Crosswalk
(RampNet#274's crosswalk_s4) and the second CurbRamp model (RampNet#107's DINOv3 seed 1) -- is
loaded from a ``.pth`` file instead, so its identity is the sha256 of the file's bytes. The rule is the same as for the hub: provenance is RESOLVED from
what was loaded, never declared, and an unknown checkpoint refuses to start (issue #39's
reasoning: PS rows are permanent and insert-only, so a guessed training date can never be
corrected afterwards).

The detector reads the file ONCE, hashes those bytes and deserializes the same bytes
(detectors/crosswalk.py, detectors/dinov3_curb_ramp.py), so the hash cannot describe a different file than the one loaded.

This module imports no torch (the test suite runs torch-free).

Example::

    >>> sha = 'ebad379b5f7c1645dc39ccb820cd18500109723ae5b1e5706c1e4521b2ab42b4'
    >>> p = provenance_for_checkpoint(sha)
    >>> p['model_id'], p['model_training_date'], p['model_revision'][:19]
    ('rampnet-crosswalk@ebad379b5f7c', '11-09-2026', 'sha256:ebad379b5f7c')
"""
import hashlib
import re

from detectors import API_VERSION, ModelProvenanceError, ps_training_date, registry

#: model_id prefix per label type: ``<prefix>@<first 12 hex of the sha256>``. Every row PS
#: already holds starts ``rampnet-``, which this keeps (Jon's call; PR description).
MODEL_ID_PREFIX = {'Crosswalk': 'rampnet-crosswalk', 'CurbRampDINOv3': 'rampnet-dinov3',
                   'NoSidewalk': 'nosidewalk-student'}   # proposal (#220): Jon has not picked this name

#: model_repo written when an unknown checkpoint runs under --allow-unknown-model-revision.
UNKNOWN_CHECKPOINT_REPO = 'unpublished:unknown-checkpoint'

# Training date (and name) per checkpoint sha256. HOW TO EXTEND IT for a new checkpoint
# (s7, a retrain): hash the file (`sha256sum`, or the refusal message prints it), add a row
# with the date the checkpoint was TRAINED and the run it came from. A Crosswalk row also needs
# `cut_off`, the confidence chosen for THAT file: scripts/crosswalk_grouping.py refuses a run
# whose gate was built at another one (cut_off_for). If the weights are ever
# pushed to Hugging Face, the hub route (KNOWN_REVISIONS) replaces this row.
KNOWN_CHECKPOINTS = {
    'ebad379b5f7c1645dc39ccb820cd18500109723ae5b1e5706c1e4521b2ab42b4': {
        'name': 'crosswalk_s4',
        'label_type': 'Crosswalk',
        'training_date': '2026-11-09',
        'cut_off': 0.23,      # registry.SPECS['Crosswalk'].operational_confidence (a test pins it)
        'model_repo': 'unpublished:RampNet#274/crosswalk_s4',
        'note': 'crosswalk_s4 seed 1, final_step_1000.pth, klone job 43075001; adopted under '
                'RampNet#274. 360,360,378 bytes. Copies: klone /gscratch/makelab/jonf/'
                'crosswalk274/v4_s1/, lab share /projects/makeabilitylab/RampNet/archives/'
                'stage1_crosswalk_detector_274/checkpoints/crosswalk_s4/'},
    # Never add a second file under CurbRampDINOv3: its .35 cut-off belongs to this one (seed 2
    # of the same recipe needs .24). Another file is another SPECS key.
    'a0500c73a087c463875cd6874c213d684ad6867103e010ea1ebc4939729b9ba3': {
        'name': 'dinov3_s1',
        'label_type': 'CurbRampDINOv3',
        'training_date': '2026-11-25',
        'model_repo': 'unpublished:RampNet#107/dinov3_s1',
        'note': 'RampNet#107 A1 seed 1, one epoch, final_step_9378.pth, DINOv3 ConvNeXt-base '
                'backbone. 359,842,530 bytes. On klone: /gscratch/makelab/jonf/'
                'rampnet_dinov3_107_s1/checkpoints/. DINOv3 License, not MIT: '
                'docs/dinov3-curb-ramp.md'},
    '5149a350f7505c2773a876b77a5cb4eb7e8a3fa87b54bf7102411e801feca817': {
        'name': 'nosidewalk_student_v2_1024',
        'label_type': 'NoSidewalk',
        'training_date': '2026-12-21',
        'model_repo': 'unpublished:sidewalk-auto-labeler#220/nosidewalk_student_v2_1024',
        'note': 'PROPOSAL, dry run only (registry.DRY_RUN_ONLY). Three heads on frozen DINOv3 '
                'ViT-L/16 features (detectors/nosidewalk.py), klone xwalk_push_1221/nosw_train/'
                'probe_feats1024.pt. 3,005,629 bytes.'},
}

# The network the checkpoint is loaded into: RampNet's rampnet/model.py, vendored verbatim as
# detectors/rampnet_keypoint.py (the detectors/rampnet_subcell.py precedent). The commit is the
# last one to touch the file (identical at RampNet main on 2026-12-24); the hash is of its
# bytes with LF line endings. tests/test_crosswalk.py checks it; to update, copy the file
# verbatim from RampNet and change both constants together.
RAMPNET_KEYPOINT_COMMIT = '7f880b7b20e4114b5c8e9457a748e47f365697ac'
RAMPNET_KEYPOINT_SHA256 = '0488a5f3b99c138176c0ddc6f00de3bb685b09aa6d5028f28ed8635102f15e92'

_SHA256_RE = re.compile(r'[0-9a-f]{64}')


def sha256_hex(data: bytes) -> str:
    """The sha256 of ``data`` as 64 lowercase hex characters."""
    return hashlib.sha256(data).hexdigest()


def cut_off_for(model_revision):
    """The confidence cut-off in the KNOWN_CHECKPOINTS row of a record's ``model_revision``, or
    None when the file is unknown or its row names no cut-off.

        >>> cut_off_for('sha256:ebad379b5f7c1645dc39ccb820cd18500109723ae5b1e5706c1e4521b2ab42b4')
        0.23
    """
    return KNOWN_CHECKPOINTS.get(str(model_revision).removeprefix('sha256:'), {}).get('cut_off')


def types_of_model(block) -> set:
    """The label types whose local checkpoint the model_* keys of ``block`` (a record, a payload or one
    ``models[T]``) identify, whatever type the record claims: by the sha256 or its first 12 hex digits, by the
    checkpoint's name, or by the type's model_id prefix (so a checkpoint missing from the table counts too).

        >>> sorted(types_of_model({'model_id': 'rampnet-crosswalk@ebad379b5f7c'}))
        ['Crosswalk']
        >>> types_of_model({'model_id': 'rampnet-model@606a11956743'})
        set()
    """
    said = [str(block.get(k) or '').lower() for k in ('model_id', 'model_revision', 'model_repo')]
    found = {t for t, prefix in MODEL_ID_PREFIX.items() if any(v.startswith(prefix + '@') for v in said)}
    return found | {known['label_type'] for sha, known in KNOWN_CHECKPOINTS.items()
                    if any(sha[:12] in v or known['name'] in v for v in said)}


def provenance_for_checkpoint(sha256, allow_unknown=False, label_type='Crosswalk') -> dict:
    """The five registry.PROVENANCE_KEYS for a checkpoint identified by its sha256.

    ``model_revision`` is ``sha256:<64 hex>``, ``model_id`` ``<prefix>@<first 12 hex>``,
    ``model_training_date`` PS's MM-DD-YYYY. Raises ModelProvenanceError when ``sha256`` is
    malformed, when the checkpoint is in KNOWN_CHECKPOINTS under another label type (a curb
    ramp checkpoint passed as a crosswalk one), or when it is unknown and ``allow_unknown`` is
    False. With ``allow_unknown`` an unknown checkpoint gets a null training date (which
    send_to_ps.py refuses) and model_repo UNKNOWN_CHECKPOINT_REPO, never a guess. A
    curb-ramp model other than the released one refuses either way: its cut-off belongs to one file.
    """
    if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
        raise ModelProvenanceError(f'not a sha256 hex digest: {sha256!r}')
    if label_type not in MODEL_ID_PREFIX:
        raise ModelProvenanceError(f'no local-checkpoint detector for label type {label_type!r}')
    known = KNOWN_CHECKPOINTS.get(sha256)
    if known is not None and known['label_type'] != label_type:
        raise ModelProvenanceError(
            f"checkpoint {sha256[:12]}... is {known['name']}, a {known['label_type']} model, "
            f"not a {label_type} one")
    if known is None and registry.other_curb_ramp_types([label_type]):
        raise ModelProvenanceError(
            f"The {label_type} checkpoint has sha256 {sha256}, which is not the weights file its "
            f"cut-off was chosen for (detectors.checkpoints.KNOWN_CHECKPOINTS). There is no "
            f"override: another file needs its own registry key and cut-off.")
    if known is None and not allow_unknown:
        raise ModelProvenanceError(
            f"The {label_type} checkpoint has sha256 {sha256}, which is not in "
            f"detectors.checkpoints.KNOWN_CHECKPOINTS, so its training date is unknown.\n"
            f"   If this is a new checkpoint, add a row for it with the date it was trained "
            f"(see the comment there).\n"
            f"   --allow-unknown-model-revision runs anyway with model_training_date null "
            f"(recorded in the manifest); send_to_ps.py will refuse that file.")
    return {
        'model_id': f'{MODEL_ID_PREFIX[label_type]}@{sha256[:12]}',
        'model_training_date': ps_training_date(known['training_date']) if known else None,
        'api_version': API_VERSION,
        'model_repo': known['model_repo'] if known else UNKNOWN_CHECKPOINT_REPO,
        'model_revision': f'sha256:{sha256}',
    }
