"""Truth rules and guards of scripts/nosidewalk_laurens.py (issue #208).

Only what the Laurens study adds on top of scripts/nosidewalk_zeroshot.py: the expert truth
rules, the snapshot cutoff, the side and direction rules, city-scoped ids, the split, the
confirmation set, the arm pin and the paired bootstrap. Geometry, pooling, AUC and pano
selection are #201's and are covered by tests/test_nosidewalk_zeroshot.py.
"""
import json
from datetime import datetime, timezone

import pytest

import nosidewalk_laurens as nl
import nosidewalk_zeroshot as nz

JON = '549187e0-82c9-4014-a48d-31f18083d575'
MIKEY = '18b26a38-24ab-402d-a64e-158fc0bb8a8a'
CROWD = '00000000-0000-0000-0000-000000000001'
AI = '51b0b927-3c8a-45b2-93de-bd878d1e5cf4'
T = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)
NORTH = [(-94.85, 42.84), (-94.85, 42.841)]          # digitized due north, ~111 m


def _label(label_id, edge, side, user=JON, tags=(), created='2026-10-01T12:00:00Z',
           label_type='NoSidewalk', lat=42.8405, lng=-94.85, pano_id='p1', heading=0.0,
           pano_x=2880, pano_width=5760, correct=''):
    """A rawLabels CSV row as csv.DictReader gives it (all strings)."""
    return {'label_id': str(label_id), 'user_id': user, 'label_type': label_type,
            'street_edge_id': str(edge), 'street_side': side or '', 'tags': json.dumps(list(tags)),
            'time_created': created, 'latitude': str(lat), 'longitude': str(lng),
            'pano_id': pano_id, 'camera_heading': str(heading), 'pano_x': str(pano_x),
            'pano_width': str(pano_width), 'correct': correct}


def _task(edge, user, completed=True, end='2026-11-01 10:00:00+00'):
    return {'street_edge_id': str(edge), 'user_id': user, 'completed': 't' if completed else 'f',
            'task_end': end}


# 1 ------------------------------------------------------------------------------------------

def test_truth_expert_sided_label_absent_crowd_ignored_unaudited_street_ignored():
    rows = [_label(1, 10, 'left'),                       # expert, sided, audited street
            _label(2, 10, 'right', user=CROWD),          # crowd label: not truth
            _label(3, 20, 'left'),                       # expert, but street 20 not complete
            _label(4, 10, 'right', label_type='CurbRamp')]
    labels = nl.expert_ns_labels(rows, T)
    assert [x['label_id'] for x in labels] == [1, 3]
    faces, n_ignored = nl.build_truth({10}, labels)
    assert faces[(10, 'left')]['truth'] == 'absent'
    assert faces[(10, 'right')]['truth'] == 'present'
    assert set(faces) == {(10, 'left'), (10, 'right')}   # street 20 is not in the study
    assert n_ignored == 1


# 2 ------------------------------------------------------------------------------------------

def test_sideless_label_never_absent_and_makes_label_free_side_unknown():
    labels = nl.expert_ns_labels([_label(1, 10, 'left'), _label(2, 10, ''),
                                  _label(3, 11, '')], T)
    faces, _ = nl.build_truth({10, 11}, labels)
    assert faces[(10, 'left')]['truth'] == 'absent'
    assert faces[(10, 'right')]['truth'] == 'unknown'     # not 'present'
    assert faces[(11, 'left')]['truth'] == 'unknown'      # a sideless label alone: no absent
    assert faces[(11, 'right')]['truth'] == 'unknown'
    assert faces[(10, 'right')]['n_sideless_street'] == 1


# 3 ------------------------------------------------------------------------------------------

def test_completion_needs_completed_expert_task_ended_by_cutoff():
    tasks = [_task(1, JON), _task(2, MIKEY),
             _task(3, CROWD), _task(4, AI),                      # completed, not expert
             _task(5, JON, completed=False),                     # expert, not completed
             _task(6, JON, end='2026-12-09 00:00:01+00'),        # completed after T
             _task(7, JON, end=''),                              # no end time
             _task(8, JON, end='2026-12-09 00:00:00+00')]        # exactly at T counts
    assert nl.expert_complete(tasks, T) == {1, 2, 8}


# 4 ------------------------------------------------------------------------------------------

def test_label_created_after_cutoff_is_ignored():
    rows = [_label(1, 10, 'left', created='2026-12-08T23:59:59.9Z'),
            _label(2, 10, 'right', created='2026-12-09T00:00:00.001Z')]
    assert [x['label_id'] for x in nl.expert_ns_labels(rows, T)] == [1]
    faces, _ = nl.build_truth({10}, nl.expert_ns_labels(rows, T))
    assert faces[(10, 'right')]['truth'] == 'present'


# 5 ------------------------------------------------------------------------------------------

def test_side_alignment_left_label_maps_to_face_at_tangent_minus_90():
    g = nz.EdgeGeom(NORTH)
    west = (42.8405, -94.85004)                           # ~3 m west of a northbound edge
    assert nl.geometric_side(g, *west) == 'left'
    pano = {'source': 'mly', 'pano_id': 'x', 'lat': 42.8405, 'lng': -94.85, 'date': '2025-11',
            'heading_deg': 0.0}
    rows = nl.laurens_view_rows(1, g, pano)
    left = next(r for r in rows if r['street_side'] == 'left')
    assert left['face_bearing_deg'] == pytest.approx((left['tangent_deg'] - 90) % 360)
    assert left['face_uid'] == 'laurens:1:left'
    labels = nl.expert_ns_labels([_label(1, 1, 'left', lat=west[0], lng=west[1])], T)
    assert nl.check_side_alignment(labels, {1: g})['agree'] == 1
    bad = nl.expert_ns_labels([_label(1, 1, 'right', lat=west[0], lng=west[1])], T)
    with pytest.raises(SystemExit):
        nl.check_side_alignment(bad, {1: g})


# 6 ------------------------------------------------------------------------------------------

def test_tier_partial_from_own_ends_abruptly_or_opposite_other_side_tag():
    rows = [_label(1, 10, 'left'),                                     # full
            _label(2, 11, 'left', tags=['ends abruptly']),             # own tag -> partial
            _label(3, 12, 'left'),
            _label(4, 12, 'right', tags=['other side has a sidewalk']),  # opposite -> 12:left partial
            _label(5, 13, 'left', tags=['other side has a sidewalk'])]   # own OSHS: still full
    faces, _ = nl.build_truth({10, 11, 12, 13}, nl.expert_ns_labels(rows, T))
    assert faces[(10, 'left')]['tier'] == 'full'
    assert faces[(11, 'left')]['tier'] == 'partial'
    assert faces[(12, 'left')]['tier'] == 'partial'
    assert faces[(12, 'right')]['tier'] == 'full'       # its opposite (12:left) has no OSHS
    assert faces[(13, 'left')]['tier'] == 'full'
    assert faces[(10, 'right')]['tier'] == ''           # present faces carry no tier


# 7 ------------------------------------------------------------------------------------------

def test_direction_rule_assigns_sideways_labels_only():
    g = nz.EdgeGeom(NORTH)
    on_street = {'lat': 42.8405, 'lng': -94.85002}      # ~1.6 m off the centerline
    far = {'lat': 42.8405, 'lng': -94.85008}            # ~6.5 m off: beyond 4 m
    # camera heading 0 (north), label at column 0.25 -> bearing 270 (west) -> left face
    west = nl.expert_ns_labels([_label(1, 1, '', heading=0.0, pano_x=1440)], T)[0]
    east = nl.expert_ns_labels([_label(2, 1, '', heading=0.0, pano_x=4320)], T)[0]
    along = nl.expert_ns_labels([_label(3, 1, '', heading=0.0, pano_x=2880)], T)[0]  # north
    oblique = nl.expert_ns_labels([_label(4, 1, '', heading=0.0, pano_x=2880 + 400)], T)[0]
    assert nl.direction_side(west, on_street, g) == 'left'
    assert nl.direction_side(east, on_street, g) == 'right'
    assert nl.direction_side(along, on_street, g) is None
    assert nl.direction_side(oblique, on_street, g) is None     # |sin 25 deg| < 0.5
    assert nl.direction_side(west, far, g) is None
    out = nl.apply_direction_rule([west, along], {'p1': on_street}, {1: g})
    assert [(x['label_id'], x['side']) for x in out] == [(1, 'left'), (3, None)]
    assert west['side'] is None                                  # the input is not mutated


# 8 ------------------------------------------------------------------------------------------

def test_every_uid_is_laurens_and_nz_city_untouched():
    g = nz.EdgeGeom(NORTH)
    pano = {'source': 'gsv', 'pano_id': 'x', 'lat': 42.8405, 'lng': -94.85, 'date': '2024-09',
            'heading_deg': 10.0}
    rows = nl.laurens_view_rows(7, g, pano)
    assert [r['face_uid'] for r in rows] == ['laurens:7:left', 'laurens:7:right']
    assert nl.face_uid(7, 'left') == 'laurens:7:left'
    nl.check_uids(rows)
    with pytest.raises(ValueError):
        nl.check_uids(rows + [{'face_uid': 'seattle:7:left'}])
    assert nz.CITY == 'seattle'
    assert nz.face_uid(7, 'left') == 'seattle:7:left'


# 9 ------------------------------------------------------------------------------------------

def test_split_is_per_street_seeded_stable_and_stratified():
    patterns = {e: ('AA' if e < 60 else 'PP' if e < 85 else 'AP') for e in range(1, 111)}
    a = nl.split_streets(patterns)
    assert a == nl.split_streets(dict(reversed(list(patterns.items()))))   # order-free
    assert a != nl.split_streets(patterns, seed=1)
    assert set(a) == set(patterns) and set(a.values()) == {'dev', 'test'}
    for pat in ('AA', 'PP', 'AP'):
        streets = [e for e, p in patterns.items() if p == pat]
        assert sum(a[e] == 'dev' for e in streets) == round(nl.DEV_FRACTION * len(streets))
    # faces of one street share the street's split
    faces = {(e, s): {'truth': 'absent'} for e in patterns for s in ('left', 'right')}
    rows = nl.face_rows_with_split(faces, a)
    assert all(r['split'] == a[r['street_edge_id']] for r in rows)


# 10 -----------------------------------------------------------------------------------------

def test_confirmation_set_disjoint_and_uses_frozen_taus():
    first = [{'street_edge_id': e, 'in_study': 'True'} for e in (1, 2, 3)]
    new = [{'street_edge_id': e, 'in_study': 'True'} for e in (2, 3, 4, 5)] + \
          [{'street_edge_id': 6, 'in_study': 'False'}]
    got = nl.confirmation_rows(first, new)
    assert sorted({int(r['street_edge_id']) for r in got}) == [4, 5]
    metrics = {'frozen_taus': {'seattle_gsv': 0.03, 'seattle_mly': 0.002,
                               'refit_gsv': 0.05, 'refit_mly': 0.004}}
    assert nl.confirm_taus(metrics) == metrics['frozen_taus']
    with pytest.raises(SystemExit):
        nl.confirm_taus({'frozen_taus': {'seattle_gsv': 0.03}})


# 11 -----------------------------------------------------------------------------------------

def test_arm_pin_matches_and_refuses_on_mismatch(tmp_path):
    nl.check_pin()                                     # the merged #201 file and metrics
    assert nl.SEATTLE_TAU_GSV == 0.030465444287729196
    f = tmp_path / 'nosidewalk_zeroshot.py'
    f.write_bytes(nl.NZ_PATH.read_bytes().replace(b'\n', b'\r\n'))
    assert nl.lf_sha256(f) == nl.PIN_NZ_SHA256         # CRLF checkout hashes the same
    f.write_bytes(nl.NZ_PATH.read_bytes() + b'# edit\n')
    with pytest.raises(SystemExit):
        nl.check_pin(nz_path=f)
    m = json.loads(nl.NZ_METRICS.read_text(encoding='utf-8'))
    m['tau_dev'] = 0.5
    mp = tmp_path / 'metrics.json'
    mp.write_text(json.dumps(m), encoding='utf-8')
    with pytest.raises(SystemExit):
        nl.check_pin(metrics_path=mp)


# 12 -----------------------------------------------------------------------------------------

def test_paired_bootstrap_same_streets_both_sources_seeded():
    rows = [{'stratum': 'D' if e < 3 else 'O', 'street_edge_id': e, 'side': s,
             'gsv': e, 'mly': e} for e in range(1, 8) for s in ('left', 'right')]

    def fn(smp):
        return {'gsv': sorted(r['gsv'] for r in smp), 'mly': sorted(r['mly'] for r in smp)}
    reps = nl.paired_bootstrap(rows, fn, n_boot=50)
    assert all(r['gsv'] == r['mly'] for r in reps)
    assert reps == nz.bootstrap(rows, fn, 50, seed=20261208)
    assert reps != nz.bootstrap(rows, fn, 50, seed=nz.SEED)
    assert nl.SEED == 20261208
