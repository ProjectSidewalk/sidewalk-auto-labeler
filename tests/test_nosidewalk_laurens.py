"""Truth rules and guards of scripts/nosidewalk_laurens.py (issue #208).

Only what the Laurens study adds on top of scripts/nosidewalk_zeroshot.py: the expert truth
rules, the snapshot cutoff, the side and direction rules, city-scoped ids, the split, the
confirmation set, the arm pin and the paired bootstrap. Tests 13-20, added after review 1
of #209, pin the boundaries, the readings and the frozen-output guards; tests 21-23, added
after review 2, pin the guards' wiring in the commands and the discordant CI. Geometry, pooling,
AUC and pano selection are #201's and are covered by tests/test_nosidewalk_zeroshot.py.
"""
import gzip
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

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


# Added 2026-12-08 after review 1 of #209: boundaries, the readings and the confirmation set
# on the real faces.csv shape. They pin the registered rules; they change none of them.

# 13 -----------------------------------------------------------------------------------------

def test_confirmation_set_from_real_faces_csv_shape():
    """The first faces.csv lists every street, in_study False included; a street that joins
    the study later must land in the confirmation set."""
    first = nz.read_csv(nl.DATA_DIR / 'faces.csv')
    outside = sorted({int(r['street_edge_id']) for r in first if not nl._bool(r['in_study'])})
    assert outside                                         # the shape the test is about
    joiner = outside[0]
    new = [dict(r, in_study='True') if int(r['street_edge_id']) == joiner else r for r in first]
    got = nl.confirmation_rows(first, new)
    assert {int(r['street_edge_id']) for r in got} == {joiner}
    assert len(got) == 2                                   # both faces of the street
    assert nl.confirmation_rows(first, first) == []


# 14 -----------------------------------------------------------------------------------------

def test_drop_direction_disagreeing_drops_only_sided_labels_looking_at_the_other_face():
    g = nz.EdgeGeom(NORTH)
    panos = {'p1': {'lat': 42.8405, 'lng': -94.85002}}
    looks_west = {'heading': 0.0, 'pano_x': 1440}           # bearing 270 -> left face
    agree = nl.expert_ns_labels([_label(1, 1, 'left', **looks_west)], T)[0]
    disagree = nl.expert_ns_labels([_label(2, 1, 'right', **looks_west)], T)[0]
    sideless = nl.expert_ns_labels([_label(3, 1, '', **looks_west)], T)[0]
    along = nl.expert_ns_labels([_label(4, 1, 'right', heading=0.0, pano_x=2880)], T)[0]
    off = nl.expert_ns_labels([_label(5, 1, 'right', pano_id='far', **looks_west)], T)[0]
    panos['far'] = {'lat': 42.8405, 'lng': -94.85008}       # beyond 4 m: rule abstains
    kept, dropped = nl.drop_direction_disagreeing([agree, disagree, sideless, along, off],
                                                  panos, {1: g})
    assert [x['label_id'] for x in kept] == [1, 3, 4, 5]
    assert dropped == ['laurens:2']


# 15 -----------------------------------------------------------------------------------------

def test_registered_constants_and_committed_split():
    assert nl.DEV_FRACTION == 0.30 and nl.SEED == 20261208 and nl.N_BOOT == 2000
    assert nl.DIR_MAX_CROSS_M == 4.0 and nl.DIR_MIN_SIN == 0.5 and nl.SIDE_ALIGN_MIN == 0.99
    assert (nl.R1_AUC, nl.R2_RECALL, nl.R2_SPECIFICITY) == (0.80, 0.50, 0.90)
    s = json.loads((nl.DATA_DIR / 'faces_summary.json').read_text(encoding='utf-8'))
    assert (s['seed'], s['dev_fraction']) == (nl.SEED, nl.DEV_FRACTION)
    assert s['split_streets'] == {'dev': 33, 'test': 77}
    faces = [r for r in nz.read_csv(nl.DATA_DIR / 'faces.csv') if nl._bool(r['in_study'])]
    patterns = {int(r['street_edge_id']): r['pattern'] for r in faces}
    split = nl.split_streets(patterns)
    assert all(split[int(r['street_edge_id'])] == r['split'] for r in faces)


# 16 -----------------------------------------------------------------------------------------

def test_boundaries_cutoff_alignment_direction_and_pin(tmp_path):
    # a label created exactly at T counts
    assert [x['label_id'] for x in nl.expert_ns_labels(
        [_label(1, 10, 'left', created='2026-12-09T00:00:00Z')], T)] == [1]
    # side alignment: 99 of 100 passes, 98 of 100 refuses
    g = nz.EdgeGeom(NORTH)
    west = {'lat': 42.8405, 'lng': -94.85004}

    def labels(n_bad):
        return nl.expert_ns_labels([_label(i, 1, 'right' if i < n_bad else 'left', **west)
                                    for i in range(100)], T)
    assert nl.check_side_alignment(labels(1), {1: g})['agree'] == 99
    with pytest.raises(SystemExit):
        nl.check_side_alignment(labels(2), {1: g})
    # direction rule: 40 deg off the street axis (|sin| 0.64) is sideways; at exactly
    # min_sin the rule still assigns (>=)
    on_street = {'lat': 42.8405, 'lng': -94.85002}
    lab = nl.expert_ns_labels([_label(1, 1, '', heading=0.0, pano_x=2880 - 640)], T)[0]
    assert nl.direction_side(lab, on_street, g) == 'left'           # bearing 320
    _, _, tangent = g.project(on_street['lat'], on_street['lng'])
    lateral = abs(math.sin(math.radians(nl.label_bearing(lab) - tangent)))
    assert nl.direction_side(lab, on_street, g, min_sin=lateral) == 'left'
    assert nl.direction_side(lab, on_street, g, min_sin=lateral + 1e-9) is None
    # the pin also covers Seattle's Mapillary tau
    m = json.loads(nl.NZ_METRICS.read_text(encoding='utf-8'))
    m['variants'][nl.MLY_VARIANT_KEY]['tau_dev'] = 0.5
    mp = tmp_path / 'metrics.json'
    mp.write_text(json.dumps(m), encoding='utf-8')
    with pytest.raises(SystemExit):
        nl.check_pin(metrics_path=mp)


# 17 -----------------------------------------------------------------------------------------

def test_street_pattern_is_order_free():
    assert nl.street_pattern('absent', 'present') == nl.street_pattern('present', 'absent') == 'AP'
    assert nl.street_pattern('unknown', 'absent') == 'AU'
    assert nl.street_pattern('present', 'present') == 'PP'


# 18 -----------------------------------------------------------------------------------------

def test_readings_r1_r2_r3_bars_are_inclusive_as_registered():
    assert nl.reading_r1([0.80, 0.95]) == 'transfers'
    assert nl.reading_r1([0.7999, 0.95]) == 'undetermined'
    assert nl.reading_r1([0.70, 0.80]) == 'undetermined'          # upper bound must be < 0.80
    assert nl.reading_r1([0.60, 0.7999]) == 'does not'
    assert nl.reading_r1(None) == 'undetermined'
    ok = {'recall': 0.50, 'specificity': 0.90}
    assert nl.reading_r2(ok, None) == 'transfers'
    low = {'recall': 0.4999, 'specificity': 0.99}
    assert nl.reading_r2(low, ok) == 'shifted'
    assert nl.reading_r2(low, {'recall': 0.9, 'specificity': 0.8999}) == 'fails'
    assert nl.reading_r2(low, None) == 'fails'
    assert nl.reading_r2({'recall': 0.9, 'specificity': 0.8999}, ok) == 'shifted'
    assert nl.reading_r3([0.001, 0.1]) == 'GSV better'
    assert nl.reading_r3([-0.1, -0.001]) == 'Mapillary better'
    assert nl.reading_r3([0.0, 0.1]) == 'no detectable gap at this n'
    assert nl.reading_r3([-0.1, 0.0]) == 'no detectable gap at this n'
    assert nl.reading_r3(None) == 'no detectable gap at this n'


# 19 -----------------------------------------------------------------------------------------

def test_metric_block_refit_on_dev_only_and_seattle_prevalence():
    rows = [{'truth': t, 's': s, 'split': sp} for t, s, sp in (
        ('absent', 0.0, 'dev'), ('absent', 0.01, 'dev'), ('absent', 0.2, 'test'),
        ('present', 0.1, 'dev'), ('present', 0.3, 'test'), ('unknown', 0.0, 'dev'),
        ('absent', None, 'dev'))]
    m = nl.metric_block(rows, 'truth', 's', tau=0.01, prevalence=0.2)
    assert (m['n'], m['n_absent'], m['n_present']) == (5, 3, 2)   # unknown and unscored out
    assert m['auc'] == pytest.approx(5 / 6)
    assert m['recall'] == pytest.approx(2 / 3) and m['specificity'] == 1.0
    assert m['precision'] == 1.0 and m['baseline_precision'] == pytest.approx(0.6)
    assert m['precision_at_seattle_prevalence'] == 1.0
    m2 = nl.metric_block(rows, 'truth', 's', tau=0.1, prevalence=0.2)   # 1 of 2 present wrong
    rec, spec = 2 / 3, 0.5
    assert m2['precision_at_seattle_prevalence'] == pytest.approx(
        rec * 0.2 / (rec * 0.2 + (1 - spec) * 0.8))
    both = [dict(r, score_mly=r['s'], score_gsv=r['s']) for r in rows]
    # dev absent scores {0.0, 0.01}: recall 0.67 needs both -> 0.01; the test absent 0.2 is unseen
    assert nl.refit_taus(both) == {'mly': 0.01, 'gsv': 0.01}
    assert nl.seattle_prevalence() == pytest.approx((4183 + 2748 / 2) / 31974)


# 20 -----------------------------------------------------------------------------------------

def test_study_snapshot_is_first_and_frozen_outputs_are_guarded(tmp_path):
    for name in ('snapshot_2026-12-09', 'snapshot_2027-01-15'):
        (tmp_path / name).mkdir()
    assert nl.study_snapshot(tmp_path).name == 'snapshot_2026-12-09'
    (tmp_path / 'snapshot_00_notes.md').write_text('x', encoding='utf-8')   # a file, not a dir
    assert nl.study_snapshot(tmp_path).name == 'snapshot_2026-12-09'
    nl.guard_frozen_out(tmp_path / 'snapshot_2026-12-09', tmp_path)     # the study: allowed
    with pytest.raises(SystemExit):
        nl.guard_frozen_out(tmp_path / 'snapshot_2027-01-15', tmp_path)
    nl.guard_frozen_out(tmp_path / 'snapshot_2027-01-15', tmp_path / 'later')   # own dir: ok
    assert nl.study_snapshot().name == 'snapshot_2026-12-09'
    (tmp_path / 'later').mkdir()
    (tmp_path / 'later' / 'metrics_confirm.json').write_text('{}', encoding='utf-8')
    args = nl.argparse.Namespace(data=str(nl.DATA_DIR), confirm=str(tmp_path / 'later'),
                                 n_boot=10)
    with pytest.raises(SystemExit, match='scored once'):
        nl.cmd_score(args)


# Added 2026-12-08 after review 2 of #209.

# 21 -----------------------------------------------------------------------------------------

def test_faces_and_panos_commands_are_wired_to_the_guards(tmp_path, monkeypatch):
    for name in ('snapshot_2026-12-09', 'snapshot_2027-01-15'):
        (tmp_path / name).mkdir()
    later = tmp_path / 'snapshot_2027-01-15'
    for cmd in (nl.cmd_faces, nl.cmd_panos):
        # a later snapshot into the dir holding the study snapshot: refused before any read
        with pytest.raises(SystemExit, match='frozen study files'):
            cmd(nl.argparse.Namespace(snapshot=str(later), out=str(tmp_path),
                                      mly_run_dir='unused', gsv_run_dir='unused'))
        # no --snapshot and a fresh --out: refused, never the study snapshot by default
        with pytest.raises(SystemExit, match='pass --snapshot'):
            cmd(nl.argparse.Namespace(snapshot=None, out=str(tmp_path / 'fresh'),
                                      mly_run_dir='unused', gsv_run_dir='unused'))

    # no --snapshot: the FIRST snapshot directory under --out is the one loaded
    class Loaded(Exception):
        pass

    def fake_load(snap):
        raise Loaded(Path(snap).name)
    monkeypatch.setattr(nl, 'load_snapshot', fake_load)
    for cmd in (nl.cmd_faces, nl.cmd_panos):
        with pytest.raises(Loaded, match='snapshot_2026-12-09'):
            cmd(nl.argparse.Namespace(snapshot=None, out=str(tmp_path),
                                      mly_run_dir='unused', gsv_run_dir='unused'))


# 22 -----------------------------------------------------------------------------------------

def test_snapshot_reruns_byte_identical_and_is_written_once(tmp_path):
    """Doc section 7 step 1 from the committed pull files, then a second write is refused."""
    snap = nl.DATA_DIR / 'snapshot_2026-12-09'
    pull = tmp_path / 'pull'
    pull.mkdir()
    for f in ('db_query.sh', 'pull.json'):
        shutil.copyfile(snap / 'pull' / f, pull / f)
    shutil.copyfile(snap / 'streets.geojson', pull / 'streets.geojson')
    (pull / 'db.txt').write_bytes(gzip.decompress((snap / 'pull' / 'db.txt.gz').read_bytes()))
    (pull / 'raw_labels.csv').write_bytes(gzip.decompress((snap / 'raw_labels.csv.gz').read_bytes()))
    out = tmp_path / 'snap'
    args = nl.argparse.Namespace(pull_dir=str(pull), cutoff='2026-12-09T04:20:00Z',
                                 out=str(out), allow_label_mismatch=False)
    nl.cmd_snapshot(args)
    for f in sorted(p.name for p in snap.iterdir() if p.is_file()):
        assert (out / f).read_bytes() == (snap / f).read_bytes(), f
    with pytest.raises(SystemExit, match='written once'):
        nl.cmd_snapshot(args)


# 23 -----------------------------------------------------------------------------------------

def _disc_rows(n_disc, n_other=6):
    """Faces for descriptive(): n_disc AP streets (Mapillary ranks 2 of 3 right, GSV all) plus
    PP streets scored 0, which would drag the AUC down if they leaked into the discordant CI."""
    rows = []

    def face(e, side, truth, pattern, mly, gsv):
        return {'street_edge_id': e, 'face_uid': f'laurens:{e}:{side}', 'pattern': pattern,
                'stratum': 'D' if pattern == 'AP' else 'O', 'truth': truth,
                'tier': 'full' if truth == 'absent' else '', 'way_type': 'residential',
                'score_mly': mly, 'score_gsv': gsv, 'swap_mly': None, 'swap_gsv': None,
                'occluded_mean_mly': 0.0, 'occluded_mean_gsv': 0.0,
                'n_observed_mly': 3, 'n_observed_gsv': 3}
    for e in range(n_disc):
        right = e % 3 != 2
        rows += [face(e, 'left', 'absent', 'AP', 0.01 if right else 0.2, 0.01),
                 face(e, 'right', 'present', 'AP', 0.2 if right else 0.01, 0.2)]
    for e in range(100, 100 + n_other):
        rows += [face(e, s, 'present', 'PP', 0.0, 0.0) for s in ('left', 'right')]
    return rows


def test_discordant_auc_ci_is_per_source_over_discordant_streets_only():
    taus = {'mly': 0.03, 'gsv': 0.03}
    rows = _disc_rows(12)
    got = nl.descriptive(rows, {}, taus, n_boot=50)
    disc = [r for r in rows if r['pattern'] == 'AP']
    reps = nz.bootstrap(disc, lambda smp: {
        src: nl.metric_block(smp, 'truth', f'score_{src}').get('auc') for src in nl.SOURCES},
        50, seed=nl.SEED)
    assert got['discordant|mly']['auc_ci95'] == nz.ci(reps, 'mly')
    assert got['discordant|gsv']['auc_ci95'] == [1.0, 1.0]
    assert got['discordant|mly']['auc_ci95'] != got['discordant|gsv']['auc_ci95']
    assert got['discordant|mly']['n_streets'] == 12
    # n_boot is honoured: 5 reps are under nz.ci's 10-value minimum, the default 2,000 are not
    assert nl.descriptive(rows, {}, taus, n_boot=5)['discordant|mly']['auc_ci95'] is None
    few = nl.descriptive(_disc_rows(nl.DISC_CI_MIN_STREETS - 1), {}, taus, n_boot=50)
    assert few['discordant|mly']['auc_ci95'] is None              # too few streets for a CI
    assert few['discordant|mly']['auc'] is not None
