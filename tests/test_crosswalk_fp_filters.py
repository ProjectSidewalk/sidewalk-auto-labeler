"""Pure-logic checks for scripts/crosswalk_fp_filters.py (no data files, no network)."""
import math

import crosswalk_fp_filters as cf


def test_angles_wrap_at_the_seam():
    assert cf.wrap180(181.0) == -179.0
    assert round(cf.circular_mean_deg([179.0, -179.0]), 6) == -180.0
    assert cf.circular_mean_deg([]) is None
    # image azimuth 0 is the centre column; the seam is +/-180
    assert cf.image_azimuth(512) == 0.0 and cf.image_azimuth(0) == -180.0


def test_heatmap_position_and_dip():
    assert cf.heatmap_pos(7906.25, 2203.125, 8000, 4000) == (1012, 282)
    assert cf.heatmap_pos(7999.0, 2000.0, 8000, 4000)[0] == 0   # wraps, never 1024
    assert cf.dip_deg(256) == 0.0 and math.isclose(cf.dip_deg(384), 45.0)


def test_beside_band_is_symmetric_and_bounded():
    assert cf.in_band(35.0, 90.0, 30, 40, 45) and cf.in_band(35.0, -90.0, 30, 40, 45)
    assert cf.in_band(35.0, 135.0, 30, 40, 45) and not cf.in_band(35.0, 136.0, 30, 40, 45)
    assert not cf.in_band(41.0, 90.0, 30, 40, 45)        # outside the dip band
    assert cf.in_band(40.0, 90.0, 30, 40, 45) and cf.in_band(30.0, 90.0, 30, 40, 45)  # inclusive
    assert cf.in_band(35.0, 0.0, 30, 40, 90)             # H = 90 is a pure dip band


def test_masks_count_sequences_or_panos_per_camera_model():
    labs = [dict(camera_model='m', sequence_id=s, pano_id=s + '1', col=11, row=276) for s in 'abc']
    labs.append(dict(camera_model='other', sequence_id='d', pano_id='d1', col=11, row=276))
    assert cf.rig_cells(labs, 8, 3) == {('m', 1, 34)}
    assert [cf.in_rig_cell(x, {('m', 1, 34)}, 8) for x in labs] == [True, True, True, False]
    # within-sequence recurrence counts panos of the label's own sequence only
    assert cf.within_sequence_recurrence(labs, 8, 2) == [False] * 4


def test_stratified_estimator_weights_and_missing_votes():
    units = [dict(stratum='k', y=1), dict(stratum='k', y=0), dict(stratum='k', y=None),
             dict(stratum='d', y=0), dict(stratum='d', y=1)]
    pop = {'k': 100, 'd': 10}
    assert cf.stratum_weights(units, pop) == {'k': 50.0, 'd': 5.0}
    p, lost, tot = cf.weighted_stats(units, [False] * 5, pop)
    assert math.isclose(p, (50 + 5) / (100 + 10)) and lost == 0 and tot == 55
    # removing the kept stratum's Agree loses 50 of 55 estimated true positives
    p, lost, tot = cf.weighted_stats(units, [True, False, False, False, False], pop)
    assert lost == 50 and math.isclose(p, 5 / 60)
    assert cf.unweighted_stats(units, [False, True, False, False, False]) == (2 / 3, 0, 2, 1, 2)


def test_offsets_and_relative_azimuth_signs():
    # camera pointing east while driving north: the centre column is 90 deg right of travel
    assert round(cf.step_offset(58.0, -134.0, 90.0, 58.001, -134.0), 6) == 90.0
    assert cf.step_offset(58.0, -134.0, 90.0, 58.0, -134.0) is None      # under 2 m: no bearing
    # with offset 90, the centre column (az_img 0) is at rel_az +90, the column 90 deg left at 0
    assert cf.rel_azimuth(512, 90.0) == 90.0 and cf.rel_azimuth(256, 90.0) == 0.0


def test_arm_b_removes_steep_labels_and_tuning_honours_eligibility():
    # tuning set: 20 Agrees at dip 10 and one at dip 40; 5 Disagrees at dip 40
    labs = ([dict(dip=10.0, vote='Agree', in_sample=False)] * 20
            + [dict(dip=40.0, vote='Agree', in_sample=False)]
            + [dict(dip=40.0, vote='Disagree', in_sample=False)] * 5
            + [dict(dip=40.0, vote='Disagree', in_sample=True),
               dict(dip=40.0, vote='Unsure', in_sample=False)])
    assert cf.arm_removed(labs, 'B', 30.0) == [False] * 20 + [True] * 8
    idx = cf.tuning_indices(labs)
    assert idx == list(range(26))                 # not the sample label, not the Unsure vote
    rows = []
    # D = 30 loses 1 of 21 Agrees (4.8%): eligible, and it beats the no-op D = 45
    params, _rem, ok = cf.tune(labs, idx, 'B', [45.0, 30.0], rows)
    assert (params, ok) == (30.0, True)
    assert [r['eligible'] for r in rows] == [True, True]
    # with 2 of 21 Agrees at dip 40 (9.5%), D = 30 is no longer eligible
    labs[0] = dict(dip=40.0, vote='Agree', in_sample=False)
    params, _rem, ok = cf.tune(labs, idx, 'B', [45.0, 30.0], [])
    assert (params, ok) == (45.0, True)
    assert cf.tune_eligible(1, 20) and not cf.tune_eligible(2, 20)


def test_decision_rule_needs_all_three_criteria():
    assert cf.arm_verdict('C', 0.0039, 0.0244, 0.0215) == ((True, True, True), True)
    assert cf.arm_verdict('C', 0.0, 0.0244, 0.0215)[1] is False       # (i) CI touches 0
    assert cf.arm_verdict('C', 0.0039, 0.05, 0.0215)[1] is False      # (ii) p must be < 0.05
    assert cf.arm_verdict('C', 0.0039, 0.0244, 0.0501)[1] is False    # (iii) loss over 5%
    assert cf.arm_verdict('C', 0.0039, 0.0244, 0.05)[1] is True       # 5% exactly passes
    assert cf.arm_verdict('none', 1.0, 0.0, 0.0)[1] is False
    # control p counts draws at least as good as the arm, not worse ones
    assert cf.control_p([0.0, 0.01, 0.02, 0.03], 0.025) == 0.25
    # D takes the better of B and C on tuning precision, then fewer labels removed
    assert cf.pick_x_arm((0.647, -347), (0.654, -366)) == 'C'
    assert cf.pick_x_arm((0.660, -347), (0.654, -366)) == 'B'


def test_cluster_bootstrap_resamples_sequences():
    units = ([dict(stratum='k', y=1, sequence_id=f's{i}') for i in range(6)]
             + [dict(stratum='k', y=0, sequence_id=f't{i}') for i in range(6)]
             + [dict(stratum='d', y=0, sequence_id=f'u{i}') for i in range(4)])
    removed = [False] * 12 + [True] * 4
    boot = cf.cluster_bootstrap(units, {'X': removed}, {'k': 100, 'd': 50}, reps=200, seed=1)
    d = boot['X']['delta']
    assert len(d) == 200 and min(d) < max(d)       # replicates vary: sequences are redrawn
