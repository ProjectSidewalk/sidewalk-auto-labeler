"""reinfer: the re-inference verifier and the band-ready file it builds (issue #20).

A run made before the storage floor (#28) holds nothing below 0.55, so its band has to
come from a fresh re-inference — and re-inference produces *new numbers*. These tests
cover the one thing that matters about that: a band built from the new file must never
POST a label the server already holds, because PS is insert-only (SidewalkWebpage#5382)
and a duplicate can never be retired.

No network, no GPU, no torch: `verify` and the band writer are pure file logic.
"""
import json

import pytest

import detectors
import reinfer
import send_to_ps

PROD = "https://ps.example/ai/submitLabelsOnPano"


def _record(detections, pano_id="PID", **pano):
    block = {"panorama_id": pano_id, "width": 16384, "height": 8192,
             "lat": 37.5, "lng": -77.4, "camera_heading": 90.0}
    block.update(pano)
    return {"detections": detections, "label_type": "CurbRamp", "model_id": "rampnet-model",
            "pano": block}


def _write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8",
                    newline="\n")
    return path


def _det(conf, x=0.5, y=0.5):
    return {"x_normalized": x, "y_normalized": y, "confidence": conf}


def _old_and_new(tmp_path, old_records, new_records, submit=True):
    """A legacy results.jsonl (with a completed 0.55 campaign) and its re-inferred sibling."""
    old = _write(tmp_path / "results.jsonl", old_records)
    new = _write(tmp_path / "results.f01.jsonl", new_records)
    if submit:
        send_to_ps.send_to_project_sidewalk = lambda payload, url, key=None: _OK
        send_to_ps.process_jsonl_file(str(old), PROD, min_confidence=0.55)
    return old, new


class _OKResponse:
    status_code, ok, text = 200, True, ""


_OK = _OKResponse()


@pytest.fixture(autouse=True)
def _no_posts(monkeypatch):
    monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk",
                        lambda payload, url, key=None: _OK)


# --- verify -------------------------------------------------------------------------------

def test_pixel_set_wraps_x_at_the_seam_as_send_to_ps_does():
    # The key verify compares must be the one PS stores: x just below (or at) 1.0 is column
    # 0, the same column transform_record ships.
    record = _record([_det(0.9, x=0.99998), _det(0.8, x=1.0), _det(0.7, x=0.0)])
    assert reinfer.pixel_set(record, 0.55) == {(0, 4096): 3}
    assert {(l["pano_x"], l["pano_y"]) for l in send_to_ps.transform_record(
        record, min_confidence=0.55)["labels"]} == {(0, 4096)}


def test_verify_reports_exact_when_the_new_file_reproduces(tmp_path):
    old, new = _old_and_new(tmp_path,
                            [_record([_det(0.9)], "A"), _record([_det(0.8)], "B")],
                            [_record([_det(0.9), _det(0.4, x=0.2)], "A"),
                             _record([_det(0.8), _det(0.35, x=0.3)], "B")])
    summary, mismatches, carry = reinfer.verify(old, new, floor=0.55, band_floor=0.30)
    assert (summary["exact"], summary["mismatch"], summary["pano_drift"]) == (2, 0, 0)
    assert summary["band_labels"] == 2 and mismatches == [] and carry == set()


def test_a_peak_that_slips_below_the_tier_does_not_reproduce(tmp_path):
    """The Richmond case: 0.550011 in July, 0.549993 now. The pixel is live, so a naive
    band would insert it a second time."""
    old, new = _old_and_new(tmp_path, [_record([_det(0.550011)], "A")],
                            [_record([_det(0.549993)], "A")])
    summary, _, carry = reinfer.verify(old, new, floor=0.55)
    assert summary["mismatch"] == 1 and carry == {"A"}


def test_a_peak_that_moves_while_staying_above_the_tier_does_not_reproduce(tmp_path):
    old, new = _old_and_new(tmp_path, [_record([_det(0.87, x=0.125, y=0.1888)], "A")],
                            [_record([_det(0.87, x=0.126, y=0.1840)], "A")])
    summary, _, carry = reinfer.verify(old, new, floor=0.55)
    assert summary["mismatch"] == 1 and carry == {"A"}


@pytest.mark.parametrize("field,value", [
    ("width", 8192), ("height", 4096), ("lat", 37.6), ("lng", -77.5), ("camera_heading", 91.0)])
def test_pano_drift_alone_stops_a_pano_reproducing(tmp_path, field, value):
    """A pano whose frame moved fails even when every detection is bit-identical: width and
    height decide the pixel key, and position is what each label inherits (SW#5361)."""
    old, new = _old_and_new(tmp_path, [_record([_det(0.9)], "A")],
                            [_record([_det(0.9)], "A", **{field: value})])
    summary, mismatches, carry = reinfer.verify(old, new, floor=0.55)
    assert summary["pano_drift"] == 1 and carry == {"A"}
    assert field in mismatches[0][1][0]


def test_a_pano_with_no_labels_at_all_is_still_checked_for_drift(tmp_path):
    """Nothing to compare on the pixel key, so this pano used to pass `exact` whatever
    happened to its metadata."""
    old, new = _old_and_new(tmp_path, [_record([_det(0.2)], "A")],
                            [_record([_det(0.2)], "A", lat=37.9)])
    summary, _, carry = reinfer.verify(old, new, floor=0.55)
    assert summary["pano_drift"] == 1 and carry == {"A"}


def test_verify_compares_at_the_tier_the_record_holds_not_the_benchmark_constant(tmp_path):
    old = _write(tmp_path / "results.jsonl", [_record([_det(0.9)], "A")])
    send_to_ps.process_jsonl_file(str(old), PROD, min_confidence=0.7)
    record = send_to_ps.load_submission_record(send_to_ps.submission_record_path(old))
    assert reinfer.server_tier(record) == 0.7


def test_server_tier_refuses_a_record_holding_two_thresholds(tmp_path):
    """Two servers at different tiers have no single "what is live" to verify against, so
    guessing one would silently pick the wrong comparison for the other."""
    record = {"endpoints": {PROD: {"submitted_lines": 1, "min_confidence": 0.55},
                            "https://other.example/ai/x": {"submitted_lines": 1,
                                                           "min_confidence": 0.7}}}
    with pytest.raises(SystemExit, match="more than one threshold"):
        reinfer.server_tier(record)


def test_server_tier_falls_back_to_the_benchmark_constant_without_a_record(tmp_path):
    assert reinfer.server_tier({}) == reinfer.BENCHMARK_CONFIDENCE


# --- the band-ready file ------------------------------------------------------------------

def test_band_file_takes_the_old_record_for_every_pano_that_did_not_reproduce(tmp_path):
    old, new = _old_and_new(
        tmp_path,
        [_record([_det(0.9)], "A"), _record([_det(0.550011)], "B")],
        [_record([_det(0.9), _det(0.4, x=0.2)], "A"),
         _record([_det(0.549993), _det(0.45, x=0.7)], "B")])
    _, _, carry = reinfer.verify(old, new, floor=0.55)
    band = tmp_path / "results.band.jsonl"
    assert reinfer.write_band_file(old, new, band, carry, 0.55) == 1

    by_id = {r["pano"]["panorama_id"]: r for r in reinfer.read_records(band)}
    # A reproduced: the new record, band label included.
    assert [d["confidence"] for d in by_id["A"]["detections"]] == [0.9, 0.4]
    # B carried over: the old record, so its 0.549993 and 0.45 are both absent and the
    # 0.550011 that is actually live is what the file describes.
    assert [d["confidence"] for d in by_id["B"]["detections"]] == [0.550011]
    assert send_to_ps.count_band_labels_in_file(band, 0.30, 0.55) == 1


def test_band_file_reproduces_the_live_label_set_exactly(tmp_path):
    """The invariant the whole design rests on: the band file's labels at the server's tier
    ARE the ones already live, so nothing it ships can be a duplicate."""
    old, new = _old_and_new(
        tmp_path,
        [_record([_det(0.9)], "A"), _record([_det(0.550011)], "B"), _record([_det(0.8)], "C")],
        [_record([_det(0.9), _det(0.4, x=0.2)], "A"),
         _record([_det(0.549993)], "B"),
         _record([_det(0.8), _det(0.31, x=0.9)], "C", lat=37.99)])
    _, _, carry = reinfer.verify(old, new, floor=0.55)
    band = tmp_path / "results.band.jsonl"
    reinfer.write_band_file(old, new, band, carry, 0.55)

    def keys(path, lo, hi=None):
        return {(r["pano"]["panorama_id"], px) for r in reinfer.read_records(path)
                for px in reinfer.pixel_set(r, lo)} if hi is None else None

    assert keys(band, 0.55) == keys(old, 0.55)
    # B slipped below the tier and C's pano moved, so only A contributes a band label.
    assert send_to_ps.count_band_labels_in_file(band, 0.30, 0.55) == 1


def test_band_file_is_identical_to_the_new_file_when_everything_reproduces(tmp_path):
    old, new = _old_and_new(tmp_path,
                            [_record([_det(0.9)], "A"), _record([_det(0.8)], "B")],
                            [_record([_det(0.9), _det(0.4, x=0.2)], "A"),
                             _record([_det(0.8)], "B")])
    _, _, carry = reinfer.verify(old, new, floor=0.55)
    band = tmp_path / "results.band.jsonl"
    assert reinfer.write_band_file(old, new, band, carry, 0.55) == 0
    assert band.read_text() == new.read_text()


def test_write_band_file_deletes_the_output_if_the_invariant_fails(tmp_path):
    """Belt and braces: the property is asserted against what was actually written, and a
    file that fails it must not be left where someone could ship from it.

    Forced here by passing an empty carry_over for a pano that genuinely drifted, which is
    what a future bug in `verify` would look like from the writer's side.
    """
    old, new = _old_and_new(tmp_path, [_record([_det(0.9)], "A")],
                            [_record([_det(0.9, x=0.6)], "A")])
    band = tmp_path / "results.band.jsonl"
    with pytest.raises(SystemExit, match="does not reproduce"):
        reinfer.write_band_file(old, new, band, carry_over=set(), tier=0.55)
    assert not band.exists()


# --- the derived submission record ---------------------------------------------------------

def test_derived_record_lets_the_ordinary_band_guard_pass(tmp_path, monkeypatch):
    """The point of the whole exercise: no --ignore-submission-guard."""
    old, new = _old_and_new(
        tmp_path,
        [_record([_det(0.9)], "A"), _record([_det(0.550011)], "B")],
        [_record([_det(0.9), _det(0.4, x=0.2)], "A"), _record([_det(0.549993)], "B")])
    _, _, carry = reinfer.verify(old, new, floor=0.55)
    band = tmp_path / "results.band.jsonl"
    reinfer.write_band_file(old, new, band, carry, 0.55)
    record_path, endpoints = reinfer.write_derived_record(old, band, 0.55)
    assert list(endpoints) == [PROD]
    assert json.loads(record_path.read_text())["derived_from"]["input_file"] == "results.jsonl"

    sent = []
    monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk",
                        lambda payload, url, key=None: sent.append(payload) or _OK)
    send_to_ps.process_jsonl_file(str(band), PROD, min_confidence=0.30, max_confidence=0.55,
                                  allow_band_old_server=True)
    # Only A had anything in the band; B was carried over and so is skipped without a POST.
    assert [p["pano"]["pano_id"] for p in sent] == ["A"]
    assert [lbl["confidence"] for lbl in sent[0]["labels"]] == [0.4]


def test_derived_record_refuses_an_incomplete_base_campaign(tmp_path):
    old = _write(tmp_path / "results.jsonl",
                 [_record([_det(0.9)], "A"), _record([_det(0.9)], "B")])
    new = _write(tmp_path / "results.f01.jsonl",
                 [_record([_det(0.9)], "A"), _record([_det(0.9)], "B")])
    send_to_ps.process_jsonl_file(str(old), PROD, min_confidence=0.55, limit=1)
    band = tmp_path / "results.band.jsonl"
    reinfer.write_band_file(old, new, band, set(), 0.55)
    with pytest.raises(SystemExit, match="COMPLETE campaign"):
        reinfer.write_derived_record(old, band, 0.55)


def test_derived_record_refuses_when_the_label_count_disagrees(tmp_path):
    """If the band file does not hold exactly the recorded number of labels at the tier, it
    is not the file that campaign describes, whatever the pixel sets said."""
    old, new = _old_and_new(tmp_path, [_record([_det(0.9)], "A")], [_record([_det(0.9)], "A")])
    band = _write(tmp_path / "results.band.jsonl",
                  [_record([_det(0.9), _det(0.95, x=0.8)], "A")])
    with pytest.raises(SystemExit, match="does not describe that campaign"):
        reinfer.write_derived_record(old, band, 0.55)


def test_derived_record_refuses_a_file_with_no_campaign(tmp_path):
    old, new = _old_and_new(tmp_path, [_record([_det(0.9)], "A")], [_record([_det(0.9)], "A")],
                            submit=False)
    band = tmp_path / "results.band.jsonl"
    reinfer.write_band_file(old, new, band, set(), 0.55)
    with pytest.raises(SystemExit, match="no submission record"):
        reinfer.write_derived_record(old, band, 0.55)


def test_verify_band_count_is_what_would_actually_ship(tmp_path):
    """The number --band-floor prints is the one an operator reads before deciding to ship,
    so it has to match what send_to_ps would deliver — rig detections included in the count
    but dropped at submission made it overstate the band (Richmond: 3,448 vs 3,436)."""
    on_rig = {"x_normalized": 0.5,
              "y_normalized": 0.5 + (detectors.NADIR_MASK_DEG + 5) / 180.0, "confidence": 0.4}
    old, new = _old_and_new(
        tmp_path,
        [_record([_det(0.9)], "A")],
        [_record([_det(0.9), _det(0.4, x=0.2), on_rig], "A")])
    summary, _, carry = reinfer.verify(old, new, floor=0.55, band_floor=0.30)
    assert carry == set()
    band = tmp_path / "results.band.jsonl"
    reinfer.write_band_file(old, new, band, carry, 0.55)
    assert summary["band_labels"] == send_to_ps.count_band_labels_in_file(band, 0.30, 0.55) == 1


def test_derived_record_counts_the_band_file_once_for_all_endpoints(tmp_path, monkeypatch):
    """The count is a property of the file, not the endpoint; re-reading a 14 MB band file
    per endpoint is a second full pass for nothing. A test-then-prod record (two endpoints)
    is the normal shape, so this is the common case, not a corner."""
    old, new = _old_and_new(tmp_path, [_record([_det(0.9)], "A")],
                            [_record([_det(0.9)], "A")], submit=False)
    base = {"submitted_lines": 1, "labels_submitted": 1, "min_confidence": 0.55}
    send_to_ps.submission_record_path(old).write_text(json.dumps({
        "input_file": "results.jsonl", "sha256": "x", "total_lines": 1,
        "endpoints": {PROD: dict(base), "https://test.example/ai/x": dict(base),
                      "https://third.example/ai/x": dict(base)},
    }), encoding="utf-8")
    band = tmp_path / "results.band.jsonl"
    reinfer.write_band_file(old, new, band, set(), 0.55)

    calls = []
    real = send_to_ps.count_band_labels_in_file
    monkeypatch.setattr(send_to_ps, "count_band_labels_in_file",
                        lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    _, endpoints = reinfer.write_derived_record(old, band, 0.55)
    assert len(endpoints) == 3
    # Two passes — one per `rig_masked` setting a record can carry — and crucially NOT one
    # per endpoint, which for a test-then-prod record over a 14 MB file is a wasted read.
    assert len(calls) == 2, "the band file is re-read per endpoint"


def test_a_co_located_peak_appearing_or_vanishing_is_caught_by_verify(tmp_path):
    """Two detections can round to the same pixel key. With a set comparison the pano read
    as `exact`, went into the band file, and only blew up later when the derived record's
    label count disagreed — after the band file had already been written."""
    twin = _det(0.9, x=0.50001)          # rounds to the same (pano_x, pano_y) as _det(0.9)
    old, new = _old_and_new(tmp_path, [_record([_det(0.9), twin], "A")],
                            [_record([_det(0.9)], "A")])
    summary, _, carry = reinfer.verify(old, new, floor=0.55)
    assert summary["mismatch"] == 1 and carry == {"A"}
    assert summary["old_labels"] == 2      # counted with multiplicity, not deduped


def test_a_failed_record_derivation_does_not_leave_a_band_file_behind(tmp_path):
    """The orphan would sit under exactly the name the docs say to ship from, and the
    `already exists` guard would then block the retry that would fix it."""
    old, new = _old_and_new(tmp_path,
                            [_record([_det(0.9)], "A"), _record([_det(0.9)], "B")],
                            [_record([_det(0.9)], "A"), _record([_det(0.9)], "B")])
    # Make the base campaign incomplete, so record derivation refuses.
    record_path = send_to_ps.submission_record_path(old)
    record = json.loads(record_path.read_text())
    record["endpoints"][PROD]["submitted_lines"] = 1
    record_path.write_text(json.dumps(record), encoding="utf-8")

    band = tmp_path / "results.band.jsonl"
    reinfer.write_band_file(old, new, band, set(), 0.55)
    assert band.exists()
    with pytest.raises(SystemExit, match="COMPLETE campaign"):
        try:
            reinfer.write_derived_record(old, band, 0.55)
        except BaseException:
            band.unlink(missing_ok=True)   # what main_cli's handler does
            raise
    assert not band.exists()


def test_a_pre_mask_campaign_is_recounted_without_the_mask(tmp_path):
    """A record with no `rig_masked` describes a campaign that shipped rig labels, and they
    are live. Recounting it with the mask on would understate the server's contents — and
    that count gates the band, so the understatement would block a safe one."""
    on_rig = {"x_normalized": 0.5,
              "y_normalized": 0.5 + (detectors.NADIR_MASK_DEG + 5) / 180.0, "confidence": 0.9}
    old, new = _old_and_new(tmp_path, [_record([_det(0.9), on_rig], "A")],
                            [_record([_det(0.9), on_rig], "A")], submit=False)
    send_to_ps.submission_record_path(old).write_text(json.dumps({
        "input_file": "results.jsonl", "sha256": "x", "total_lines": 1,
        "endpoints": {PROD: {"submitted_lines": 1, "labels_submitted": 2,   # both went live
                             "min_confidence": 0.55}},                      # no rig_masked
    }), encoding="utf-8")
    band = tmp_path / "results.band.jsonl"
    reinfer.write_band_file(old, new, band, set(), 0.55)
    _, endpoints = reinfer.write_derived_record(old, band, 0.55)   # must not raise
    assert endpoints[PROD]["labels_submitted"] == 2


# ---------------------------------------------------- --ids (issue #56, PR #96 review)

def _run_with(tmp_path, ids):
    run = tmp_path / "run"
    run.mkdir()
    _write(run / "results.jsonl", [_record([], pano_id=pid, lat=45.0 + i, lng=-122.0)
                                   for i, pid in enumerate(ids)])
    return run


def test_ids_select_exactly_those_panos_in_list_order(tmp_path):
    run = _run_with(tmp_path, ["A", "B", "C", "D"])
    assert reinfer.select_todo(run, set(), ["C", "A"]) == [("C", 47.0, -122.0), ("A", 45.0, -122.0)]
    assert reinfer.select_todo(run, {"C"}, ["C", "A"]) == [("A", 45.0, -122.0)]
    # without --ids: the whole run, unchanged behaviour
    assert [t[0] for t in reinfer.select_todo(run, {"B"})] == ["A", "C", "D"]
    with pytest.raises(SystemExit, match="no record"):
        reinfer.select_todo(run, set(), ["A", "ZZZ"])


def test_id_list_file(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("A\n\n# a comment\nB  # trailing\nA\n", encoding="utf-8")
    assert reinfer.read_id_list(path) == ["A", "B"]


def test_ids_needs_out_and_refuses_verify(tmp_path):
    run = _run_with(tmp_path, ["A"])
    ids = tmp_path / "ids.txt"
    ids.write_text("A\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        reinfer.main_cli([str(run), "--ids", str(ids)])
    with pytest.raises(SystemExit):
        reinfer.main_cli([str(run), "--ids", str(ids), "--out", str(tmp_path / "c.jsonl"),
                          "--verify"])


def test_ids_refuse_a_non_gsv_run(tmp_path):
    run = _run_with(tmp_path, ["A"])
    (run / "manifest.json").write_text(json.dumps({"imagery_source": "mapillary"}),
                                       encoding="utf-8")
    with pytest.raises(SystemExit, match="GSV path"):
        reinfer.reinfer(run, tmp_path / "c.jsonl", 1, None, ids=["A"])


# --- coarse-cell diagnostic (#111) -----------------------------------------------------------

def test_a_coarse_cell_flip_is_reported_but_still_carried_over(tmp_path):
    """#111: a peak that moved 7 heatmap cells (112 px on a 16384-wide pano) is the same ramp
    decoded at the neighbouring coarse cell. --verify names it as a flip, but the pano does
    NOT reproduce: the band file must take the old record, whose labels are the live ones."""
    x0 = 1000 / 16384
    old, new = _old_and_new(tmp_path,
                            [_record([_det(0.9, x=x0)], "A"), _record([_det(0.9)], "B")],
                            [_record([_det(0.9, x=x0 + 112 / 16384), _det(0.4, x=0.2)], "A"),
                             _record([_det(0.9), _det(0.4, x=0.3)], "B")])
    summary, _, carry = reinfer.verify(old, new, floor=0.55, band_floor=0.30)
    assert (summary["exact"], summary["mismatch"]) == (1, 1) and carry == {"A"}
    cc = summary["coarse_cell"]
    assert (cc["panos"], cc["panos_agree_within_cell"]) == (1, 1)
    assert cc["pairs"]["flip"] == 1 and cc["unpaired_old"] == cc["unpaired_new"] == 0
    assert summary["band_labels"] == 1              # only B's, never the moved pano's

    band = tmp_path / "results.band.jsonl"
    reinfer.write_band_file(old, new, band, carry, 0.55)
    assert [r["detections"] for r in reinfer.read_records(band)][0] == [_det(0.9, x=x0)]


def test_cell_agreement_pairs_one_to_one_and_leaves_the_rest_unpaired():
    from collections import Counter
    old = Counter({(1000, 4000): 1, (5000, 4000): 1})
    new = Counter({(1016, 4000): 1, (9000, 4000): 1})         # one neighbour, one far
    pairs, lone_old, lone_new = reinfer.cell_agreement(old, new, 16384, 8192)
    assert pairs == {"grid_neighbour": 1} and (lone_old, lone_new) == (1, 1)


# --- why a pano did not reproduce (#111 item 3) ----------------------------------------------

def test_cell_pairs_reports_which_keys_paired_and_cell_agreement_is_unchanged():
    from collections import Counter
    old = Counter({(1000, 4000): 1, (5000, 4000): 1, (7000, 4000): 1})
    new = Counter({(1016, 4000): 1, (9000, 4000): 1, (7112, 4000): 1})
    pairs, lone_old, lone_new = reinfer.cell_pairs(old, new, 16384, 8192)
    assert pairs == [((1000, 4000), (1016, 4000), "grid_neighbour"),
                     ((7000, 4000), (7112, 4000), "flip")]
    assert (lone_old, lone_new) == ([(5000, 4000)], [(9000, 4000)])
    assert reinfer.cell_agreement(old, new, 16384, 8192) == (
        Counter({"grid_neighbour": 1, "flip": 1}), 1, 1)


def _px(px):
    return px / 16384


def test_mismatch_classes_threshold_flip_jitter_and_appeared(tmp_path):
    x0 = _px(1000)
    old_recs = [_record([_det(0.550011, x=x0)], "T"),                 # slips under the tier
                _record([_det(0.9, x=x0)], "F"),                      # moves 7 cells
                _record([_det(0.9, x=x0)], "J"),                      # moves 1 cell
                _record([_det(0.9, x=x0)], "N"),                      # gains a far peak
                _record([_det(0.9, x=x0)], "D"),                      # the pano moved
                _record([_det(0.9, x=x0)], "X")]                      # reproduces
    new_recs = [_record([_det(0.549993, x=x0)], "T"),
                _record([_det(0.9, x=_px(1112))], "F"),
                _record([_det(0.9, x=_px(1016))], "J"),
                _record([_det(0.9, x=x0), _det(0.8, x=_px(9000))], "N"),
                _record([_det(0.9, x=x0)], "D", lat=37.6),
                _record([_det(0.9, x=x0)], "X")]
    old, new = _old_and_new(tmp_path, old_recs, new_recs)
    rows = []
    summary, mismatches, carry = reinfer.verify(old, new, floor=0.55, rows=rows)
    assert summary["mismatch_classes"] == {"pano_drift": 1, "border_band_only": 0,
                                           "new_or_lost": 1, "threshold": 1, "flip": 1,
                                           "off_grid": 0, "jitter": 1}
    assert summary["key_classes"] == {"threshold_down": 1, "threshold_up": 0, "vanished": 0,
                                      "appeared": 1}
    # nothing the decision reads moved: the same verify without rows gives the same answer
    base, base_mm, base_carry = reinfer.verify(old, new, floor=0.55)
    assert carry == base_carry == {"T", "F", "J", "N", "D"}
    assert mismatches == base_mm and base == summary
    assert (summary["exact"], summary["mismatch"], summary["pano_drift"]) == (1, 4, 1)
    assert summary["coarse_cell"]["pairs"]["flip"] == 1
    assert list(summary)[:8] == ["old_panos", "new_panos", "missing", "exact", "mismatch",
                                 "pano_drift", "old_labels", "coarse_cell"]
    by_id = {r["pano_id"]: r for r in rows}
    assert by_id["D"]["drift_fields"] == "lat" and by_id["D"]["pairs_flip"] == ""
    assert (by_id["F"]["pairs_flip"], by_id["T"]["threshold_down"]) == (1, 1)


def test_threshold_up_and_vanished_are_told_apart():
    rec = lambda dets: _record(dets)  # noqa: E731
    x0 = _px(1000)
    # a below-tier old peak that rises over the tier: threshold, not new
    cls, n = reinfer.classify_mismatch(rec([_det(0.5, x=x0)]), rec([_det(0.6, x=_px(1016))]), 0.55)
    assert (cls, n["threshold_up"], n["appeared"]) == ("threshold", 1, 0)
    # a tier peak with nothing at all on the other side: lost
    cls, n = reinfer.classify_mismatch(rec([_det(0.9, x=x0)]), rec([_det(0.4, x=_px(5000))]), 0.55)
    assert (cls, n["vanished"], n["threshold_down"]) == ("new_or_lost", 1, 0)
    # a 3-cell move above the tier
    cls, _ = reinfer.classify_mismatch(rec([_det(0.9, x=x0)]), rec([_det(0.9, x=_px(1048))]), 0.55)
    assert cls == "off_grid"
    # the border rule wins over everything but drift
    cls, _ = reinfer.classify_mismatch(rec([_det(0.9, x=x0)]), rec([]), 0.55, border_only=True)
    assert cls == "border_band_only"


def test_mismatch_csv_is_written_with_verify(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    x0 = _px(1000)
    old, new = _old_and_new(run, [_record([_det(0.9, x=x0)], "F"), _record([_det(0.9)], "X")],
                            [_record([_det(0.9, x=_px(1112))], "F"), _record([_det(0.9)], "X")])
    out = tmp_path / "m.csv"
    with pytest.raises(SystemExit):
        reinfer.main_cli([str(run), "--verify", "--mismatch-csv", str(out)])
    assert out.read_text(encoding="utf-8").splitlines() == [
        ",".join(reinfer.MISMATCH_FIELDS), "F,flip,0,0,0,1,0,0,0,0,"]
    printed = capsys.readouterr().out
    assert "0 pano_drift, 0 border_band_only, 0 new_or_lost, 0 threshold, 1 flip" in printed
    assert printed.index("coarse-cell diagnostic") < printed.index("why not reproduced")
    with pytest.raises(SystemExit):
        reinfer.main_cli([str(run), "--mismatch-csv", str(out)])     # needs --verify


def test_a_pano_differing_only_in_the_border_band_is_classed_so(tmp_path):
    """#130 x #111 item 3: a seam-band peak that appears is the border rule, not new."""
    old, new = _old_and_new(tmp_path, [_record([_det(0.9)], "B")],
                            [_record([_det(0.9), _det(0.9, x=2 / 1024)], "B")])
    summary, _, carry = reinfer.verify(old, new, floor=0.55)
    assert carry == {"B"} and summary["border_band"]["panos_only_in_band"] == 1
    assert summary["mismatch_classes"]["border_band_only"] == 1
    assert summary["mismatch_classes"]["new_or_lost"] == 0


def test_a_gated_campaign_is_recounted_under_its_recorded_gate(tmp_path):
    """Issue #192. reinfer is CurbRamp-only and CurbRamp is ungated today, so this branch is
    reached only by a record that carries `range_gate_deg` (a future gated CurbRamp). Pinned
    so the recount stays the gated one: ungated it would be 2 and refuse the band."""
    near, far = _det(0.9, y=0.6), _det(0.9, x=0.3, y=0.5)      # far: on the horizon
    old, new = _old_and_new(tmp_path, [_record([near, far], "A")],
                            [_record([near, far], "A")], submit=False)
    send_to_ps.submission_record_path(old).write_text(json.dumps({
        "input_file": "results.jsonl", "sha256": "x", "total_lines": 1,
        "endpoints": {PROD: {"submitted_lines": 1, "labels_submitted": 1, "min_confidence": 0.55,
                             "rig_masked": True, "range_gate_deg": 5.625}},
    }), encoding="utf-8")
    band = tmp_path / "results.band.jsonl"
    reinfer.write_band_file(old, new, band, set(), 0.55)
    _, endpoints = reinfer.write_derived_record(old, band, 0.55)
    assert (endpoints[PROD]["labels_submitted"], endpoints[PROD]["range_gate_deg"]) == (1, 5.625)


def test_a_resume_without_its_cache_keeps_what_the_output_holds(tmp_path, monkeypatch):
    """Mistake: resuming from <out>.processed alone, which wrote every pano a second time and
    the first new one onto a line a kill had cut short."""
    import sys
    from types import SimpleNamespace

    import main
    import sources
    from conftest import make_provenance
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text('{"imagery_source": "gsv"}')
    _write(run / "results.jsonl", [_record([], pano_id=p) for p in "ABC"])
    out = _write(run / "out.jsonl", [_record([], pano_id=p) for p in "AB"])
    out.write_text(out.read_text()[:-9])
    monkeypatch.setattr(sources, "get_source", lambda name: SimpleNamespace(prepare=lambda: None))
    monkeypatch.setitem(sys.modules, "detectors.curb_ramp", SimpleNamespace(
        CurbRampDetector=lambda **kw: SimpleNamespace(provenance=make_provenance())))
    monkeypatch.setattr(main, "curb_ramp_detector", None, raising=False)
    monkeypatch.setattr(main, "process_pano", lambda source, pid, lat, lon: {
        "status": "success", "pano_id": pid, "pano": _record([], pano_id=pid)["pano"],
        "detections": []})
    monkeypatch.setattr(reinfer, "report_detector", lambda *a: None)
    reinfer.reinfer(run, out, workers=1, limit=None)
    assert [json.loads(l)["pano"]["panorama_id"] for l in out.read_text().splitlines()] == [
        "A", "B", "C"]
