"""Tests for the pano-position check and the reposition tool (SidewalkWebpage#5361):
offsets against a synthetic street grid, the per-sequence verdict, the position-field
switch in the Mapillary record builder, and the run-dir binding to one field."""
import json

import pytest

import geo
import main
import position_check
import reposition
import send_to_ps
from sources import mapillary
from test_sources_mapillary import make_meta

LAT0, LNG0 = 42.85, -94.85


def _frame():
    return geo.LocalFrame(LAT0, LNG0)


def _grid_osm(frame, spacing_m=100.0, count=3):
    """A count x count grid of named N-S and E-W streets around the frame origin."""
    elements = []
    lo, hi = -spacing_m * (count - 1) / 2, spacing_m * (count - 1) / 2
    for i in range(count):
        c = lo + i * spacing_m
        (lat_a, lng_a), (lat_b, lng_b) = frame.to_latlng(c, lo), frame.to_latlng(c, hi)
        elements.append({"type": "way", "tags": {"name": f"NS{i}"},
                         "geometry": [{"lat": lat_a, "lon": lng_a}, {"lat": lat_b, "lon": lng_b}]})
        (lat_a, lng_a), (lat_b, lng_b) = frame.to_latlng(lo, c), frame.to_latlng(hi, c)
        elements.append({"type": "way", "tags": {"name": f"EW{i}"},
                         "geometry": [{"lat": lat_a, "lon": lng_a}, {"lat": lat_b, "lon": lng_b}]})
    return {"elements": elements}


def test_measure_point_signs_and_axes():
    frame = _frame()
    index = position_check.StreetIndex(position_check.street_segments(_grid_osm(frame), frame))
    # A cardinal grid: family a is N-S (positive east), family b is E-W (positive north).
    assert index.theta0 == pytest.approx(0.0, abs=1e-6)
    assert index.axes()["a"] == {"streets": "N-S streets", "pos": "east", "neg": "west"}
    # 5 m east of the central N-S street (x=0), far from any E-W street.
    m = position_check.measure_point(index, 5.0, 40.0)
    assert m["street"] == "NS1"
    assert m["a"] == pytest.approx(5.0) and m["b"] is None and m["cross"] == pytest.approx(5.0)
    # 3 m south of the central E-W street (y=0).
    m = position_check.measure_point(index, 40.0, -3.0)
    assert m["street"] == "EW1"
    assert m["b"] == pytest.approx(-3.0) and m["a"] is None
    # Nothing within 30 m of a street: not scored.
    assert position_check.measure_point(index, 1000.0, 1000.0) is None


def _mapillary_record(pano_id, seq, raw_en, sfm_en, frame):
    raw_lat, raw_lng = frame.to_latlng(*raw_en)
    sfm_lat, sfm_lng = frame.to_latlng(*sfm_en)
    meta = make_meta(sequence=seq,
                     geometry={"type": "Point", "coordinates": [raw_lng, raw_lat]},
                     computed_geometry={"type": "Point", "coordinates": [sfm_lng, sfm_lat]})
    return {"detections": [], "pano": mapillary.build_pano_record(pano_id, 0.0, 0.0, meta)}


MANIFEST = {"run_name": "synthetic", "imagery_source": "mapillary"}
AREA = {"type": "Polygon", "coordinates": [[[LNG0 - 0.01, LAT0 - 0.01], [LNG0 + 0.01, LAT0 - 0.01],
                                             [LNG0 + 0.01, LAT0 + 0.01], [LNG0 - 0.01, LAT0 + 0.01],
                                             [LNG0 - 0.01, LAT0 - 0.01]]]}


def _northbound(seq, raw_x, sfm_x, frame, n=25):
    """A sequence driving north along NS1 (x=0) with each field at a fixed east offset."""
    return [_mapillary_record(f"{seq}{k}", seq, (raw_x, -80 + k * 6), (sfm_x, -80 + k * 6), frame)
            for k in range(n)]


def _offsets(seq, raw_xs, sfm_xs, frame):
    """A sequence driving north on NS1 (x=0) with a per-pano east offset for each field, on
    the block between EW1 (y=0) and EW2 (y=100) so no pano snaps to a cross street."""
    return [_mapillary_record(f"{seq}{k}", seq, (rx, 8 + 3 * k), (sx, 8 + 3 * k), frame)
            for k, (rx, sx) in enumerate(zip(raw_xs, sfm_xs))]


def _check(records, frame, **kw):
    return position_check.check_run(MANIFEST, AREA, records, _grid_osm(frame), **kw)


def test_check_run_flags_the_drifted_sequence_and_recommends_raw():
    frame = _frame()
    # Sequence A drives north on NS1: raw GPS on the line, SfM 8 m west of it.
    records = _northbound("A", 0.5, -7.5, frame)
    # Sequence B drives east on EW1: both fields within a lane of the line.
    for k in range(30):
        x = -90 + k * 6
        records.append(_mapillary_record(f"b{k}", "B", (x, 1.0), (x, -1.0), frame))
    result = _check(records, frame)

    assert result["submitted_field"] == "sfm"  # build_pano_record wrote computed_geometry
    assert result["flagged_sequences"] == ["A"]
    by_id = {s["sequence_id"]: s for s in result["sequences"]}
    assert by_id["A"]["recommended"] == "raw" and by_id["A"]["flagged"]
    assert by_id["A"]["sfm_minus_raw_east_m"] == pytest.approx(-8.0, abs=0.05)
    assert not by_id["B"]["flagged"]
    assert by_id["A"]["bias_m"]["sfm"]["a"] == pytest.approx(-7.5, abs=0.05)
    # Whole-run across-N-S summary sees A's SfM positions 7.5 m west of the line.
    assert result["fields"]["sfm"]["across_a"]["median"] == pytest.approx(-7.5, abs=0.05)
    assert result["fields"]["raw"]["across_a"]["median"] == pytest.approx(0.5, abs=0.05)
    assert result["fields"]["raw"]["across_a"]["neg_share"] == 0.0
    assert by_id["A"]["submitted_field"] == "sfm" and not by_id["A"]["beyond_snap"]

    # The check must be able to confirm its own fix: after reposition.py moves A to raw
    # the file is mixed by design (A on raw, B still on SfM), and the verdict has to be
    # on what each sequence actually submitted — not on the run-wide majority field.
    fixed = [{**rec, "pano": reposition.reposition_pano(rec["pano"], "raw")} if rec["pano"]["sequence_id"] == "A"
             else rec for rec in records]
    again = _check(fixed, frame)
    assert again["flagged_sequences"] == [] and again["both_off_sequences"] == []
    again_by_id = {s["sequence_id"]: s for s in again["sequences"]}
    assert again_by_id["A"]["submitted_field"] == "raw" and again_by_id["A"]["recommended"] == "raw"
    assert again_by_id["B"]["submitted_field"] == "sfm"
    assert again["submitted_field"] == "sfm"  # the run-wide majority, kept for the report


def test_alternating_lane_offsets_flag_on_the_paired_metric_not_the_signed_bias():
    """SfM 6 m off on every pano, alternately east and west (a lane offset on a street
    driven both ways): the signed bias cancels to ~0 and #60's rule saw nothing, while every
    label sits 6 m off. Raw is uniformly 0.5 m off. The paired metric sees 5.5 m per pano."""
    frame = _frame()
    sfm = [6.0 if k % 2 else -6.0 for k in range(24)]
    result = _check(_offsets("A", [0.5] * 24, sfm, frame), frame)
    row = result["sequences"][0]
    assert row["bias_m"]["sfm"]["max_abs"] < position_check.RESOLUTION_FLOOR_M  # the old rule's blind spot
    assert row["cross_track_median_m"]["sfm"] == pytest.approx(6.0, abs=0.05)
    assert row["paired_median_m"] == pytest.approx(5.5, abs=0.05) and row["raw_closer_share"] == 1.0
    assert row["paired_verdict"] == "raw" and row["flagged"] and row["recommended"] == "raw"
    assert result["flagged_sequences"] == ["A"]


def test_a_closer_but_twice_as_scattered_field_is_not_a_fix():
    """Jitter is per-pano error too: raw is 3 m closer at the median but its cross-track IQR
    is 2x SfM's (> MAX_IQR_RATIO), so the sequence is reported off the street, not flagged."""
    frame = _frame()
    sfm = [5.0 if k % 2 else 7.0 for k in range(24)]      # median 6, IQR 2
    raw = [1.0 if k % 2 else 5.0 for k in range(24)]      # median 3, IQR 4
    row = _check(_offsets("A", raw, sfm, frame), frame)["sequences"][0]
    assert row["cross_track_iqr_m"] == {"submitted": 2.0, "sfm": 2.0, "raw": 4.0}
    assert row["paired_verdict"] == "raw"                  # closer, pano by pano...
    assert row["both_off"] and not row["flagged"]          # ...but not a fix
    assert row["recommended"] == "sfm"


def test_an_alternative_that_is_worse_is_never_recommended():
    """Richmond-shaped (jKtaJMek7wQl5AOH28qdcm): the submitted field is grossly off, the
    other is further off still. Reported both_off; never flagged toward the worse field."""
    frame = _frame()
    result = _check(_offsets("A", [9.0] * 24, [6.0] * 24, frame), frame)
    row = result["sequences"][0]
    assert row["paired_median_m"] == pytest.approx(-3.0, abs=0.05) and row["paired_verdict"] == "sfm"
    assert row["both_off"] and not row["flagged"] and row["recommended"] == "sfm"
    assert result["flagged_sequences"] == [] and result["both_off_sequences"] == ["A"]


def test_a_difference_inside_the_resolution_floor_is_undecidable_and_never_gates():
    """1.5 m per pano is inside the ~1.75 m the OSM reference floors at: whichever field
    is 'closer', the check cannot see it, so it reports and does not act."""
    frame = _frame()
    # Submitted 3 m off: not off the street at all; the 1.5 m difference is just reported.
    row = _check(_offsets("A", [1.5] * 24, [3.0] * 24, frame), frame)["sequences"][0]
    assert row["undecidable"] and row["paired_verdict"] == "undecidable"
    assert not row["off_street"] and not row["flagged"] and not row["both_off"]
    # Submitted 6 m off: off the street, but a 1.5 m "fix" is not one the check can vouch for.
    result = _check(_offsets("A", [4.5] * 24, [6.0] * 24, frame), frame)
    row = result["sequences"][0]
    assert row["undecidable"] and row["off_street"] and row["both_off"] and not row["flagged"]
    assert result["paired"]["undecidable"] == 1 and result["paired"]["share_below_floor"] == 1.0
    # ...while the same 6 m with raw 2.8 m closer (> the floor) is a fix.
    assert _check(_offsets("A", [3.2] * 24, [6.0] * 24, frame), frame)["flagged_sequences"] == ["A"]


def test_a_pano_past_the_end_of_a_street_is_measured_to_its_end():
    """Mistake: measuring to the endless line through a street, which puts a pano that has
    drifted past a dead end "on the street"."""
    index = position_check.StreetIndex([(0.0, 0.0, 0.0, 100.0, "Dead End", "k")])
    assert index.nearest(0.0, 50.0)[0] == 0.0
    assert index.nearest(0.0, 120.0)[0] == 20.0 == index.nearest(0.0, -20.0)[0]
    assert index.nearest(0.0, 131.0) is None


def test_the_smallest_judged_sequence_is_gated_and_one_on_the_street_is_not():
    """Mistake: a rule boundary off by one step. A drifted sequence of exactly min_sequence
    panos passes unseen; or one within 5 m is flagged, and moving it duplicates its labels."""
    frame = _frame()
    assert _check(_northbound("A", 0.5, -7.5, frame, n=20), frame)["flagged_sequences"] == ["A"]
    near = _check(_northbound("A", 0.5, -4.5, frame), frame)
    assert near["sequences"][0]["paired_verdict"] == "raw"             # closer by 4 m...
    assert near["flagged_sequences"] == near["both_off_sequences"] == []   # ...but not off


def test_a_sequence_beyond_the_snap_cap_is_flagged_not_passed():
    frame = _frame()
    # SfM 45 m east of NS1 (and 55 m from NS2): nothing within MAX_SNAP_M, so it has no
    # bias at all — the worst drift must not read as clean. Raw sits on the line.
    result = _check(_northbound("A", 0.5, 45.0, frame), frame)
    row = result["sequences"][0]
    assert row["beyond_snap"] and row["flagged"] and row["recommended"] == "raw"
    # The 12 panos passing the E-W cross streets still snap (to them), so the sequence does
    # have a bias; it is the 13 that snap to nothing that carry the signal.
    assert row["not_near_a_street"] == {"submitted": 13, "sfm": 13, "raw": 0}
    assert result["flagged_sequences"] == ["A"]
    # Both fields beyond the cap: reported as both_off, no recommendation to act on.
    result = _check(_northbound("A", 45.0, 45.0, frame), frame)
    assert result["flagged_sequences"] == [] and result["both_off_sequences"] == ["A"]


def test_partial_overpass_answers_are_refused_and_never_cached(tmp_path, monkeypatch):
    good = {"elements": [{"type": "way", "geometry": [{"lat": LAT0, "lon": LNG0}], "tags": {}}]}
    assert position_check.validate_osm_payload(good) is None
    # Overpass reports a timeout or memory exhaustion as HTTP 200 + `remark`, with whatever
    # elements it had produced so far.
    assert "remark" in position_check.validate_osm_payload({**good, "remark": "runtime error: Query timed out"})
    assert position_check.validate_osm_payload({"elements": []}) == "zero streets returned"
    assert position_check.validate_osm_payload({"version": 0.6}) is not None

    # A cached bad answer is refetched and replaced, not reused.
    cache = tmp_path / "osm_streets.json"
    cache.write_text(json.dumps({"elements": [], "remark": "runtime error"}), encoding="utf-8")
    monkeypatch.setattr(position_check, "fetch_osm_streets", lambda bbox: dict(good))
    payload, path, cached = position_check.load_or_fetch_streets(tmp_path, AREA)
    assert not cached and path == cache
    assert position_check.validate_osm_payload(json.load(open(cache, encoding="utf-8"))) is None
    # A good cache built with the current highway filter is reused as-is.
    payload, path, cached = position_check.load_or_fetch_streets(tmp_path, AREA)
    assert cached and payload["_query"]["highway"] == position_check.STREET_HIGHWAY_RE
    # An explicit --osm file the user supplied is refused rather than overwritten.
    theirs = tmp_path / "theirs.json"
    theirs.write_text(json.dumps({"elements": []}), encoding="utf-8")
    with pytest.raises(SystemExit):
        position_check.load_or_fetch_streets(tmp_path, AREA, theirs)


def test_report_geometry_helpers():
    w = (0.0, 0.0, 800.0, 400.0)
    # A long straight crossing the window with both endpoints far outside is still drawn.
    assert position_check._segment_hits_window((-500.0, 200.0), (1300.0, 200.0), w, 60)
    assert not position_check._segment_hits_window((-500.0, 600.0), (1300.0, 600.0), w, 60)
    assert position_check._segment_hits_window((100.0, 100.0), (100.0, 100.0), w, 60)  # degenerate, inside
    # The densest 800 x 400 box may be anchored on an empty cell: two clusters 700 m apart
    # fit in one window only when its SW corner sits in the empty ground before them.
    pts = [(50.0, 350.0)] * 5 + [(750.0, 50.0)] * 5
    x0, y0, x1, y1 = position_check.densest_window(pts)
    assert x0 <= 50 and x1 >= 750 and y0 <= 50 and y1 >= 350


def test_reposition_pano_switches_field_and_stays_submittable():
    meta = make_meta(geometry={"type": "Point", "coordinates": [-77.4300, 37.5400]})
    pano = mapillary.build_pano_record("img-1", 0.0, 0.0, meta)
    assert (pano["lng"], pano["lat"]) == (-77.4360, 37.5407)  # SfM by default

    moved = reposition.reposition_pano(pano, "raw")
    assert (moved["lng"], moved["lat"]) == (-77.4300, 37.5400)
    assert moved["position_field"] == "geometry"
    assert pano["lat"] == 37.5407  # input untouched
    assert reposition.reposition_pano(moved, "sfm")["lat"] == 37.5407  # round trip

    # The extra key rides along to PS like every other provenance field.
    payload = send_to_ps.transform_record({"detections": [], "pano": moved})
    assert payload["pano"]["position_field"] == "geometry"
    assert payload["pano"]["lat"] == 37.5400

    # Non-Mapillary blocks are refused rather than guessed at.
    assert reposition.reposition_pano({"source": "gsv", "lat": 1, "lng": 2}, "raw") is None


def test_build_pano_record_honours_position_field(monkeypatch):
    meta = make_meta(geometry={"type": "Point", "coordinates": [-77.4300, 37.5400]})
    monkeypatch.setattr(mapillary, "POSITION_FIELD", "raw")
    pano = mapillary.build_pano_record("img-1", 0.0, 0.0, meta)
    assert (pano["lng"], pano["lat"]) == (-77.4300, 37.5400)
    # An unreconstructed image (no computed_geometry) falls back to the GPS fix.
    monkeypatch.setattr(mapillary, "POSITION_FIELD", "sfm")
    pano = mapillary.build_pano_record("img-2", 0.0, 0.0, make_meta(computed_geometry=None,
                                        geometry={"type": "Point", "coordinates": [-77.4300, 37.5400]}))
    assert (pano["lng"], pano["lat"]) == (-77.4300, 37.5400)


def test_run_dir_is_bound_to_one_position_field(tmp_path):
    geom = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}
    run_dir = tmp_path / "city"
    manifest = main.load_or_init_run_dir(run_dir, "city.geojson", geom, "hash", "mapillary", position_field="raw")
    assert manifest["mapillary_position"] == "raw"
    assert json.load(open(run_dir / "manifest.json"))["mapillary_position"] == "raw"
    main.load_or_init_run_dir(run_dir, "city.geojson", geom, "hash", "mapillary", position_field="raw")
    with pytest.raises(SystemExit):
        main.load_or_init_run_dir(run_dir, "city.geojson", geom, "hash", "mapillary", position_field="sfm")
    # A manifest from before the flag is an SfM run.
    del manifest["mapillary_position"]
    main.save_manifest(run_dir / "manifest.json", manifest)
    main.load_or_init_run_dir(run_dir, "city.geojson", geom, "hash", "mapillary", position_field="sfm")


def test_beyond_snap_with_an_off_street_alternative_still_flags():
    frame = _frame()
    # SfM beyond the cap for most of the sequence, raw 3.5 m off (over the threshold but
    # tens of metres better): that is a fix, not "both off".
    result = _check(_northbound("A", 3.5, 45.0, frame), frame)
    row = result["sequences"][0]
    assert row["beyond_snap"] and row["flagged"] and row["recommended"] == "raw"


def test_truncated_street_cache_is_refetched(tmp_path, monkeypatch):
    good = {"elements": [{"type": "way", "geometry": [{"lat": LAT0, "lon": LNG0}], "tags": {}}]}
    cache = tmp_path / "osm_streets.json"
    cache.write_text('{"elements": [{"type": "way", "geo', encoding="utf-8")  # Ctrl-C mid-write
    monkeypatch.setattr(position_check, "fetch_osm_streets", lambda bbox: dict(good))
    _payload, _path, cached = position_check.load_or_fetch_streets(tmp_path, AREA)
    assert not cached and json.load(open(cache, encoding="utf-8"))["_query"]["highway"]
    assert not list(tmp_path.glob("*.tmp"))


def test_a_street_cache_from_another_highway_filter_is_refetched(tmp_path, monkeypatch):
    """Mistake: scoring panos against streets chosen by an older filter."""
    good = {"elements": [{"type": "way", "geometry": [{"lat": LAT0, "lon": LNG0}], "tags": {}}]}
    monkeypatch.setattr(position_check, "fetch_osm_streets", lambda bbox: dict(good))
    cache = tmp_path / "osm_streets.json"
    for highway, reused in (("^primary$", False), (position_check.STREET_HIGHWAY_RE, True)):
        cache.write_text(json.dumps({**good, "_query": {"highway": highway}}), encoding="utf-8")
        assert position_check.load_or_fetch_streets(tmp_path, AREA)[2] is reused


def _write_run(run_dir, records, frame):
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(json.dumps({**MANIFEST, "run_name": run_dir.name}), encoding="utf-8")
    (run_dir / "area.geojson").write_text(json.dumps(AREA), encoding="utf-8")
    (run_dir / "osm_streets.json").write_text(json.dumps({**_grid_osm(frame), "_query": {
        "highway": position_check.STREET_HIGHWAY_RE}}), encoding="utf-8")
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def test_cli_loop_check_reposition_recheck(tmp_path):
    """The whole offline loop: flag -> reposition -> confirm the output in place, with the
    outputs of the confirmation written beside the .check file, never over the run's own."""
    frame = _frame()
    run = tmp_path / "city"
    _write_run(run, _northbound("A", 0.5, -7.5, frame), frame)
    assert position_check.main([str(run)]) == 1
    verdict = (run / "position_check.json").read_bytes()

    assert reposition.main([str(run / "results.jsonl"), "--from-check"]) == 0
    check = run / "results.check.jsonl"
    assert check.exists()
    assert position_check.main([str(run), "--results", str(check)]) == 0
    assert (run / "results.check.position_check.json").exists()
    assert (run / "position_check.json").read_bytes() == verdict  # the run's own verdict is untouched

    # A bare --from-check on the .check file reads the verdict written beside it.
    assert reposition.main([str(check), "--from-check"]) == 0  # "nothing to do": nothing flagged there

    # reposition.py never writes a results.jsonl, whatever the source...
    with pytest.raises(SystemExit):
        reposition.main([str(check), "--field", "sfm", "--out", str(run / "results.jsonl")])
    # ...and another run's results.jsonl is refused rather than scored against this area
    # and written over that run's tracked verdict.
    other = tmp_path / "other"
    _write_run(other, _northbound("B", 0.5, 0.5, frame), frame)
    with pytest.raises(SystemExit):
        position_check.main([str(run), "--results", str(other / "results.jsonl")])
    assert not (other / "position_check.json").exists()


def test_run_check_records_the_results_hash_and_names_outputs_by_file(tmp_path):
    import hashlib
    frame = _frame()
    run = tmp_path / "city"
    _write_run(run, _northbound("A", 0.5, 0.5, frame), frame)
    result = position_check.run_check(run, report=False)
    assert result["results_sha256"] == hashlib.sha256((run / "results.jsonl").read_bytes()).hexdigest()
    assert json.load(open(run / "position_check.json"))["results_sha256"] == result["results_sha256"]
    assert not (run / "position_report.html").exists()
    assert position_check.check_path_for(run / "results.jsonl") == run / "position_check.json"
    assert position_check.check_path_for(run / "results.check.jsonl") == run / "results.check.position_check.json"
    assert position_check.report_path_for(run / "results.check.jsonl") == run / "results.check.position_report.html"
    assert position_check.load_check(run / "results.check.jsonl")[0] is None
    assert position_check.load_check(run / "results.jsonl")[0]["results_sha256"] == result["results_sha256"]


def test_reposition_refuses_a_file_that_is_already_live(tmp_path, capsys):
    """Frame consistency (issue #62): PS places a label once, at insert, so shipping a
    repositioned submitted file would duplicate labels that are live. reposition.py refuses, naming what would move, unless
    the whole-city decision is typed out; a rewrite that moves nothing is not refused."""
    frame = _frame()
    run = tmp_path / "city"
    _write_run(run, _northbound("A", 0.5, -7.5, frame), frame)
    results = run / "results.jsonl"
    record = {"input_file": "results.jsonl", "sha256": position_check.file_sha256(results),
              "total_lines": 25, "endpoints": {"https://ps.example/ai/submitLabelsOnPano": {
                  "submitted_lines": 25, "labels_submitted": 40, "min_confidence": 0.3}}}
    position_check.submission_record_for(results).write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(SystemExit, match=r"25 pano\(s\) would sit elsewhere than where results\.jsonl put them"
                                         r".*25 line\(s\), 40 label\(s\) live"):
        reposition.main([str(results), "--field", "raw"])
    assert not (run / "results.raw.jsonl").exists() and not list(run.glob("*.tmp"))

    # The same file on the field it already carries moves nothing: nothing to protect.
    assert reposition.main([str(results), "--field", "sfm"]) == 0

    assert reposition.main([str(results), "--field", "raw", "--reposition-live-city"]) == 0
    assert (run / "results.raw.jsonl").exists()
    assert "WARNING (--reposition-live-city)" in capsys.readouterr().out

    # The check itself reports the live campaign beside its verdict.
    result = position_check.run_check(run, report=False)
    assert result["live_campaigns"] == [{"endpoint": "https://ps.example/ai/submitLabelsOnPano",
                                         "submitted_lines": 25, "labels_submitted": 40}]
    assert result["rule"] == position_check.RULE


def test_reposition_never_overwrites_a_submitted_campaign_file(tmp_path):
    """The default output name can be a file that already shipped (Laurens' results.check.jsonl);
    overwriting it would put other panos under the hash its submission record vouches for."""
    frame = _frame()
    run = tmp_path / "city"
    _write_run(run, _northbound("A", 0.5, -7.5, frame), frame)
    shipped = run / "results.raw.jsonl"
    shipped.write_text("{}\n", encoding="utf-8")
    position_check.submission_record_for(shipped).write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="submitted campaign file"):
        reposition.main([str(run / "results.jsonl"), "--field", "raw"])
    assert shipped.read_text(encoding="utf-8") == "{}\n"


def test_beyond_snap_with_an_alternative_that_is_itself_off_the_street_is_both_off():
    """The alternative is only a fix if it is on the street by the rule's own definition
    (median cross-track <= GROSS_OFF_STREET_M), not merely back within snapping reach."""
    frame = _frame()
    result = _check(_northbound("A", 12.0, 45.0, frame), frame)
    row = result["sequences"][0]
    assert row["beyond_snap"] and row["off_street"] and not row["flagged"] and row["both_off"]
    assert result["flagged_sequences"] == [] and result["both_off_sequences"] == ["A"]


def _record_campaign(results, at, lines=None):
    total = len(results.read_text(encoding="utf-8").splitlines())
    position_check.submission_record_for(results).write_text(json.dumps(
        {"input_file": results.name, "total_lines": total, "endpoints": {
            "https://ps.example/ai/submitLabelsOnPano": {
                "submitted_lines": lines or total, "labels_submitted": 9, "min_confidence": 0.3,
                "last_submission_utc": at}}}), encoding="utf-8")


def test_reposition_reads_sibling_campaigns_newest_first(tmp_path):
    """reposition.py uses send_to_ps's newest-wins rule over every record in the directory:
    once a newer campaign put a sequence on raw, repositioning the old file to raw matches
    what is live, and repositioning it back to SfM is what would move panos."""
    frame = _frame()
    run = tmp_path / "city"
    _write_run(run, _northbound("A", 0.5, -7.5, frame), frame)
    results = run / "results.jsonl"
    _record_campaign(results, "2026-09-05T00:00:00Z")                       # live at SfM...
    assert reposition.main([str(results), "--field", "raw", "--out", str(run / "fix.jsonl"),
                            "--reposition-live-city"]) == 0                  # the decision, made once
    _record_campaign(run / "fix.jsonl", "2026-09-24T00:00:00Z")             # ...then resent at raw

    assert reposition.main([str(results), "--field", "raw", "--out", str(run / "again.jsonl")]) == 0
    with pytest.raises(SystemExit, match=r"25 pano\(s\) would sit elsewhere than where fix\.jsonl put them"):
        reposition.main([str(run / "again.jsonl"), "--field", "sfm", "--out", str(run / "back.jsonl")])
    assert not (run / "back.jsonl").exists()


def test_reposition_moves_only_the_sequences_it_was_told_to(tmp_path):
    """Mistake: moving a sequence nobody flagged. Its panos are then sent at a second
    position, which duplicates every live label on them."""
    frame = _frame()
    run = tmp_path / "city"
    _write_run(run, [r for s in "AB" for r in _northbound(s, 0.5, -7.5, frame, n=2)], frame)
    results, out = run / "results.jsonl", run / "out.jsonl"
    before = position_check.pano_positions_by_id(results)
    assert reposition.main([str(results), "--field", "raw", "--sequences", "A",
                            "--out", str(out)]) == 0
    after = position_check.pano_positions_by_id(out)
    assert {pid for pid in before if before[pid] != after[pid]} == {"A0", "A1"}

    check = tmp_path / "check.json"
    check.write_text(json.dumps({"sequences": [
        {"sequence_id": "A", "flagged": True, "recommended": "raw"},
        {"sequence_id": "B", "flagged": False, "recommended": "raw"},
        {"sequence_id": "C", "flagged": True, "recommended": None}]}), encoding="utf-8")
    assert reposition.plan_from_check(check)[0] == {"A": "raw"}
    for extra in (["--sequences", "B"], ["--field", "raw"]):     # two plans at once
        with pytest.raises(SystemExit) as stop:
            reposition.main([str(results), "--from-check", str(check), *extra])
        assert stop.value.code == 2


def test_reposition_refuses_when_it_cannot_tell_what_is_live(tmp_path):
    """Mistake: "cannot read what is live" taken as "nothing is"; and writing over the input,
    the only copy of the positions that were sent."""
    frame = _frame()
    run = tmp_path / "city"
    _write_run(run, _northbound("A", 0.5, -7.5, frame, n=2), frame)
    src = (run / "results.jsonl").rename(run / "city.jsonl")
    text = src.read_bytes()
    with pytest.raises(SystemExit, match="overwrite the input"):
        reposition.main([str(src), "--field", "raw", "--out", str(src)])
    gone = run / "gone.jsonl"                                    # its record outlived the file
    gone.write_text("{}\n", encoding="utf-8")
    _record_campaign(gone, "2026-09-05T00:00:00Z")
    gone.unlink()
    with pytest.raises(SystemExit, match="gone.jsonl is not present"):
        reposition.main([str(src), "--field", "raw"])
    position_check.submission_record_for(gone).write_text("<<<<<<< HEAD", encoding="utf-8")
    with pytest.raises(SystemExit, match="refusing: .*not a readable submission record"):
        reposition.main([str(src), "--field", "raw"])
    assert src.read_bytes() == text and not (run / "city.raw.jsonl").exists()


def test_reposition_leaves_no_temp_file_on_error(tmp_path):
    frame = _frame()
    run = tmp_path / "city"
    _write_run(run, _northbound("A", 0.5, -7.5, frame), frame)
    results = run / "results.jsonl"
    with open(results, "a", encoding="utf-8") as f:
        f.write('{"pano": \n')                                              # a truncated last line
    with pytest.raises(ValueError):
        reposition.main([str(results), "--field", "raw"])
    assert not list(run.glob("*.tmp")) and not (run / "results.raw.jsonl").exists()


# ---- GPS timing: reported, never gating

def _timed_records(lag_s, frame, prefix='', who='someone', scale=1.0, submitted_e=0.0, **kw):
    """`scale` slows the car; `submitted_e` puts the submitted (SfM) position that far east of the raw fix."""
    from test_gps_lag import drive
    out = []
    for i, (x, y, h, seq, t) in enumerate(zip(*drive(lag_s, **kw))):
        x, y = x * scale, y * scale
        rec = _mapillary_record(f'{prefix}p{i}', f'{prefix}{seq}', (x, y), (x + submitted_e, y), frame)
        rec['pano']['camera_heading'] = float(h)
        rec['pano']['source_metadata'].update(captured_at=float(t) * 1000, creator={'username': who},
                                              computed_compass_angle=float(h))
        out.append(rec)
    return out


def test_a_late_fix_is_reported_and_gates_nothing(capsys):
    pytest.importorskip('numpy')
    frame = _frame()
    result = _check(_timed_records(3.0, frame), frame)
    row, = result['gps_timing']['contributors']
    assert row['verdict'] == 'propose_refusal' and abs(row['lag_s'] - 3) < .2 and row['submitted_move_m'] > 15
    assert result['rule'] == position_check.RULE          # the gate's own rule is untouched
    assert 'someone' not in json.dumps(result['gps_timing'])
    position_check.print_timing(result['gps_timing'])
    assert 'trails' in capsys.readouterr().out


def test_an_on_time_fix_is_ok_and_too_few_turns_is_not():
    pytest.importorskip('numpy')
    frame = _frame()
    verdict = lambda recs: position_check.gps_timing(recs, frame)['contributors'][0]  # noqa: E731
    assert verdict(_timed_records(0.0, frame))['verdict'] == 'no_lag_found'
    few = verdict(_timed_records(3.0, frame, turns=False))
    assert few['verdict'] == 'cannot_judge' and few['reason'] and few['lag_s'] is None
    assert position_check.gps_timing([{'pano': {'source': 'gsv', 'lat': 0, 'lng': 0}}], frame) is None


def test_the_camera_compass_is_never_used_for_timing():
    pytest.importorskip('numpy')
    frame = _frame()
    recs = _timed_records(3.0, frame)
    for rec in recs:
        del rec['pano']['source_metadata']['computed_compass_angle']     # camera_heading is still there
    row, = position_check.gps_timing(recs, frame)['contributors']
    assert row['verdict'] == 'cannot_judge' and row['panos_usable'] == 0


def test_an_odd_pano_is_left_out_of_the_timing_report():
    pytest.importorskip('numpy')
    frame = _frame()
    recs = _timed_records(3.0, frame)
    recs[5]['pano']['source_metadata']['captured_at'] = '2026-05-01T10:00:00Z'
    recs[6]['pano']['source_metadata']['computed_compass_angle'] = float('nan')
    recs[7]['pano']['sequence_id'] = None
    row, = position_check.gps_timing(recs, frame)['contributors']
    assert row['panos_usable'] == row['panos'] - 3 and row['verdict'] == 'propose_refusal'
    assert row['raw_move_m'] > 15 and 'NaN' not in json.dumps(row)


def test_a_failing_timing_report_does_not_cost_the_check(capsys, monkeypatch):
    frame = _frame()
    recs = _timed_records(3.0, frame) if pytest.importorskip('numpy') else []
    import gps_lag
    monkeypatch.setattr(gps_lag, 'turn_lag', lambda *a, **k: 1 / 0)
    result = _check(recs, frame)
    assert result['rule'] == position_check.RULE and 'flagged_sequences' in result
    assert 'ZeroDivisionError' in result['gps_timing']['error'] and result['gps_timing']['contributors'] == []
    position_check.print_timing(result['gps_timing'])
    assert 'NOT RUN' in capsys.readouterr().out


def _timing(records, frame):
    pytest.importorskip('numpy')
    timing = position_check.gps_timing(records, frame)
    json.dumps(timing, allow_nan=False)
    return timing


def _lines(timing, capsys):
    capsys.readouterr()
    position_check.print_timing(timing)
    return capsys.readouterr().out


def _off(row, **want):
    """The items of `disagreeing` with these values."""
    return [d for d in row['disagreeing'] if all(d[k] == v for k, v in want.items())]


def test_late_sequences_read_alone_are_listed(capsys):
    """28 sequences on time hide 2 late ones (24 m) from the pooled lag, narrow interval and all."""
    frame = _frame()
    timing = _timing(_timed_records(0.0, frame, n_seq=28)
                     + _timed_records(3.0, frame, prefix='late', n_seq=2, seed=5)[1:], frame)     # lates1 is larger
    row, = timing['contributors']
    assert row['verdict'] == 'no_lag_found' and row['coverage']['sequences_read_alone'] == 30
    item, = row['disagreeing']
    assert (item['read'], item['sequences'], item['panos_share'], item['reason']) == ('alone', 2, 0.0666, None)
    assert 2.8 < item['lag_s'][0] <= item['lag_s'][1] < 3.2 and item['largest_sequences'] == ['lates1', 'lates0']
    assert item['lag_s'] == sorted(row['per_sequence'][k]['lag_s'] for k in item['largest_sequences'])
    out = _lines(timing, capsys)
    assert 'SEQUENCES TO LOOK AT in 1' in out and 'LOOK AT 2 sequence(s), 6.7% of the panos, e.g. lates1' in out


def _short(records, seconds):
    """Each sequence cut to its first `seconds`: turns enough to pool, too few to read alone."""
    start = {}
    for rec in records:
        p = rec['pano']
        start.setdefault(p['sequence_id'], p['source_metadata']['captured_at'])
    return [r for r in records if r['pano']['source_metadata']['captured_at']
            < start[r['pano']['sequence_id']] + seconds * 1000]


@pytest.mark.parametrize('lag', [3.0, -3.0, 0.8])
def test_late_sequences_too_short_to_read_alone_are_read_together(lag, capsys):
    """Half the contributor is off and no one sequence can show it; neither does the pooled lag. The on-time
    short ones must not average it away either."""
    frame = _frame()
    records = (_timed_records(0.0, frame, n_seq=8) + _short(_timed_records(0.0, frame, prefix='s', n_seq=12, seed=7), 80)
               + _short(_timed_records(lag, frame, prefix='off', n_seq=52, seed=5), 80))
    timing = _timing(records, frame)
    row, = timing['contributors']
    assert row['coverage']['sequences_read_alone'] == 8
    item, = _off(row, read='together', reason=None)
    assert abs(item['lag_s'] - lag) < 0.2 and item['panos_share'] > (0.4 if lag == 0.8 else 0.49)
    assert f"LOOK AT {item['sequences']} sequence(s)" in _lines(timing, capsys)


def test_short_late_sequences_are_read_apart_from_short_on_time_ones(capsys):
    frame = _frame()
    timing = _timing(_short(_timed_records(0.0, frame, prefix='s', n_seq=30, seed=7), 80)
                     + _short(_timed_records(3.0, frame, prefix='off', n_seq=10, seed=5), 80), frame)
    row, = timing['contributors']
    item, = row['disagreeing']
    assert row['verdict'] == 'no_lag_found' and item['sequences'] == 10 and abs(item['lag_s'] - 3) < 0.2
    # nor is a small contributor's listing folded into the count of small ones
    timing['contributors'].insert(0, dict(row, contributor=2, panos=10 ** 6, disagreeing=[]))
    assert 'LOOK AT 10 sequence(s)' in _lines(timing, capsys)


def test_a_wide_reading_is_counted_but_not_offered(capsys):
    """Unlike lags in the leftover sequences do not make one reading, and still cannot go unprinted."""
    frame = _frame()
    records = _timed_records(0.0, frame, n_seq=8)
    for i, lag in enumerate((1.0, 2.0, 3.0, 4.0, 5.0, 6.0)):
        records += _short(_timed_records(lag, frame, prefix=f'v{i}', n_seq=1, seed=5 + i), 80)
    timing = _timing(records, frame)
    item, = _off(timing['contributors'][0], read='together')
    assert item['sequences'] == 6 and 'wider than' in item['reason']
    out = _lines(timing, capsys)
    assert 'not settled: 6 sequence(s)' in out and 'LOOK AT' not in out


def test_coverage_adds_up_over_all_the_contributors_panos(capsys):
    frame = _frame()
    records = (_timed_records(0.0, frame, n_seq=6) + _short(_timed_records(0.0, frame, prefix='s', n_seq=5, seed=7), 80)
               + _timed_records(0.0, frame, prefix='line', n_seq=2, turns=False))
    unusable = _timed_records(0.0, frame, prefix='bare', n_seq=1)
    for rec in unusable:
        del rec['pano']['source_metadata']['computed_compass_angle']
    timing = _timing(records + unusable, frame)
    c = timing['contributors'][0]['coverage']
    assert (c['sequences_read_alone'], c['sequences_with_turns'], c['sequences']) == (6, 11, 13)
    assert (c['read_alone_share'], c['not_read_alone_share'], c['no_turns_share']) == (0.6, 0.1, 0.3)
    out = _lines(timing, capsys)
    assert 'no lag found 100%' in out and 'read alone: 6 of 13 sequences, 60.0% of the panos' in out
    assert 'LOOK AT' not in out


def _stub(monkeypatch, frame, lag_s, ci95, scale=1.0, **sequences):
    """The row for a contributor whose readings are given: {sequence: (lag, ci95)}."""
    pytest.importorskip('numpy')
    import gps_lag
    real = gps_lag.turn_lag

    def fake(*a, **k):
        r = real(*a, **{**k, 'n_boot': 2})
        r.update(status='ok', reason=None, lag_s=lag_s, ci95=ci95)
        for name, (lag, ci) in sequences.items():
            if name in r['per_sequence']:
                r['per_sequence'][name].update(lag_s=lag, rough_lag_s=lag, ci95=ci)
        return r
    monkeypatch.setattr(gps_lag, 'turn_lag', fake)
    row, = position_check.gps_timing(_timed_records(lag_s, frame, scale=scale), frame)['contributors']
    return row


def test_a_wide_interval_supports_a_refusal_only(monkeypatch):
    frame = _frame()
    assert _stub(monkeypatch, frame, 2.0, [0.6, 3.8])['verdict'] == 'propose_refusal'      # wholly past 0.5 s
    monkeypatch.undo()
    assert _stub(monkeypatch, frame, -2.0, [-3.8, -0.6])['verdict'] == 'propose_refusal'   # and a lead likewise
    monkeypatch.undo()
    small = _stub(monkeypatch, frame, 1.2, [0.6, 3.8], scale=0.2)                          # a move under 3 m
    assert small['verdict'] == 'cannot_judge' and 'wider than' in small['reason']
    monkeypatch.undo()
    assert _stub(monkeypatch, frame, 2.0, [0.3, 3.8])['verdict'] == 'cannot_judge'
    monkeypatch.undo()
    assert _stub(monkeypatch, frame, 0.0, [-0.25, 0.25])['verdict'] == 'no_lag_found'      # 0.5 s is not over


def test_a_sequence_with_a_wide_interval_is_not_read_alone(monkeypatch):
    row = _stub(monkeypatch, _frame(), 2.0, [1.9, 2.1], s0=(1.3, [0.6, 3.2]), s1=(1.3, [1.2, 1.4]))
    item, = _off(row, read='alone')
    assert item['largest_sequences'] == ['s1']
    item, = _off(row, read='together')               # it is not dropped either
    assert item['largest_sequences'] == ['s0']
    assert position_check._apart(1.1, 0.6) == position_check._apart(1.2, 0.7) == False  # noqa: E712


def test_one_endless_bend_says_nothing_about_the_lag():
    """At a constant yaw rate every lag fits as well as any other, so the interval, not the best lag, speaks."""
    np = pytest.importorskip('numpy')
    frame, rng = _frame(), np.random.default_rng(0)
    records = _timed_records(0.0, frame)
    for i, rec in enumerate(records):
        a = np.radians(9.0 * (i % 400))
        lat, lng = frame.to_latlng(*(rng.normal(0, 0.3, 2) + [-51 * np.cos(a), 51 * np.sin(a)]))
        meta = rec['pano']['source_metadata']
        meta['geometry'] = {'type': 'Point', 'coordinates': [lng, lat]}
        meta['computed_compass_angle'] = float(np.degrees(a) + rng.normal(0, 2)) % 360
    row, = _timing(records, frame)['contributors']
    assert row['samples'] > 1000 and row['verdict'] == 'cannot_judge' and 'wider than' in row['reason']
    assert row['coverage']['sequences_read_alone'] == 0


def test_two_opposite_halves_are_not_one_lead(capsys):
    frame = _frame()
    timing = _timing(_timed_records(3.0, frame, n_seq=3)
                     + _timed_records(-3.0, frame, prefix='early', n_seq=3, seed=5), frame)
    row, = timing['contributors']
    assert _off(row, read='alone')[0]['sequences'] == 3 and 'LOOK AT 3' in _lines(timing, capsys)
    assert row['verdict'] == 'cannot_judge' and row['ci95'][0] < 0 < row['ci95'][1]


def test_an_early_fix_is_refused_too(capsys):
    frame = _frame()
    timing = _timing(_timed_records(-1.5, frame), frame)
    row, = timing['contributors']
    assert row['verdict'] == 'propose_refusal' and abs(row['lag_s'] + 1.5) < .2
    position_check.print_summary(_check(_timed_records(-1.5, frame), frame))      # the summary prints it
    out = capsys.readouterr().out
    line, = [ln for ln in out.splitlines() if ln.startswith('!! contributor')]
    assert 'leads' in line and str(row['ci95'][0]) in line and 'proposed' in line and 'two known' in line
    # however small the contributor, its line is not folded into the count of small ones
    timing['contributors'].insert(0, dict(row, contributor=2, panos=10 ** 6, verdict='no_lag_found'))
    assert '!! contributor 1 (' in _lines(timing, capsys)


def test_the_proposal_needs_both_a_lag_and_a_move():
    frame = _frame()
    slow, = _timing(_timed_records(1.0, frame, scale=0.3), frame)['contributors']
    assert slow['lag_s'] > position_check.MAX_LAG_S and slow['submitted_move_m'] < position_check.MAX_LAG_MOVE_M
    assert slow['verdict'] == 'lag_small_move'       # there is a lag, so never 'no lag found'
    far, = _timing(_timed_records(0.0, frame, submitted_e=8.0), frame)['contributors']
    assert abs(far['lag_s']) < 0.2 and far['submitted_move_m'] > 7 and far['raw_move_m'] < 1
    assert far['verdict'] == 'no_lag_found'


def test_the_raw_fix_is_read_and_the_correction_undoes_its_lag():
    """The submitted position is where the car really was; the raw fix is 3 s behind it."""
    frame = _frame()
    records, truth = _timed_records(3.0, frame), _timed_records(0.0, frame)
    for rec, true in zip(records, truth):
        rec['pano'].update(lat=true['pano']['lat'], lng=true['pano']['lng'])
        rec['pano']['source_metadata']['computed_geometry'] = true['pano']['source_metadata']['computed_geometry']
    row, = _timing(records, frame)['contributors']
    assert abs(row['lag_s'] - 3) < .2 and row['raw_move_m'] > 15 and row['submitted_move_m'] < 2
    assert row['verdict'] == 'lag_small_move'      # late, but not what was submitted


def test_contributors_are_judged_apart():
    frame = _frame()
    rows = _timing(_timed_records(0.0, frame, n_seq=6)
                   + _timed_records(3.0, frame, prefix='b', who='other', n_seq=5, seed=5), frame)['contributors']
    assert [(r['contributor'], r['verdict']) for r in rows] == [(1, 'no_lag_found'), (2, 'propose_refusal')]


def test_panos_that_cannot_be_shifted_do_not_dilute_the_move():
    frame = _frame()
    records = _timed_records(3.0, frame, n_seq=5)
    extra = _timed_records(3.0, frame, prefix='x', n_seq=6, seed=5)
    for i, rec in enumerate(extra):
        rec['pano']['sequence_id'] = f'pair{i // 2}'
    row, = _timing(records + extra, frame)['contributors']
    assert row['verdict'] == 'propose_refusal' and row['submitted_move_m'] > 15
    assert row['panos_not_shifted'] >= len(extra)


def test_odd_ids_and_contributors_without_usable_panos():
    frame = _frame()
    records = _timed_records(3.0, frame)
    records[0]['pano']['source_metadata']['creator'] = 'a string'
    for rec in records[1:900]:
        rec['pano']['sequence_id'] = ''
    bare = _timed_records(0.0, frame, prefix='n', who='nobody', n_seq=1)
    for rec in bare:
        del rec['pano']['source_metadata']['captured_at']
    timing = _timing(records + bare, frame)
    assert 'error' not in timing
    main_row = timing['contributors'][0]
    assert not {'', 'None'} & (set(main_row['largest_sequences']) | set(main_row['per_sequence']))
    empty = next(r for r in timing['contributors'] if r['panos'] == len(bare))
    assert set(empty) == set(main_row) and empty['lag_s'] is None and 'capture time' in empty['reason']


def test_small_unjudged_contributors_are_counted_in_print(capsys):
    frame = _frame()
    records = _timed_records(0.0, frame)
    for i in range(3):
        records += _timed_records(0.0, frame, prefix=f'n{i}', who=f'n{i}', n_seq=1)[:50]
    position_check.print_timing(_timing(records, frame))
    out = capsys.readouterr().out
    assert "3 smaller contributor(s) (150 panos)" in out and "can't judge 100%; details" in out
