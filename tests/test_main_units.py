"""Unit tests for main.py's pure helpers (no network, no model)."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import main
from conftest import make_process_result as _result, make_provenance


def test_latlon_to_tile_known_values():
    # Zoom 0 is a single world tile; the origin is (0, 0).
    assert main.latlon_to_tile(0.0, 0.0, 0) == (0, 0)
    # Bend, OR at zoom 17 (the coverage-scan zoom) — regression-pinned values,
    # cross-checked against the standard Slippy Map formula.
    x, y = main.latlon_to_tile(44.058, -121.315, 17)
    assert (x, y) == (21366, 47630)


def test_latlon_to_tile_monotonic():
    # x grows eastward, y grows southward.
    x_w, y_n = main.latlon_to_tile(45.0, -122.0, 12)
    x_e, y_s = main.latlon_to_tile(44.0, -121.0, 12)
    assert x_e > x_w and y_s > y_n


def test_geojson_hash_stable_across_key_order():
    a = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
    b = {"coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]], "type": "Polygon"}
    assert main.get_geojson_hash(a) == main.get_geojson_hash(b)
    # Any coordinate change must change the hash (this is the run-dir guard).
    c = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 2], [0, 0]]]}
    assert main.get_geojson_hash(a) != main.get_geojson_hash(c)


def test_load_processed_ids(tmp_path):
    assert main.load_processed_ids(tmp_path / "missing.txt") == set()
    cache = tmp_path / "cache.txt"
    cache.write_text("abc\ndef\nabc\n")
    assert main.load_processed_ids(cache) == {"abc", "def"}


def test_build_output_line_shape():
    line = main.build_output_line(_result(), make_provenance())
    assert line["detections"] == [
        {"x_normalized": 0.5, "y_normalized": 0.25, "confidence": 0.9}]
    assert line["label_type"] == "CurbRamp"
    # Provenance comes from the resolved snapshot (issue #39): the three keys PS stores per
    # label, in the formats it parses, plus the full revision for everything else.
    assert line["model_id"] == "rampnet-model@606a11956743"
    assert line["model_training_date"] == "08-21-2025"
    assert line["api_version"] == "1.0.0"
    assert line["model_repo"] == "projectsidewalk/rampnet-model"
    assert line["model_revision"] == "606a11956743f7eb328d9207769034752f6191f4"
    # The source-built pano block passes through untouched (its shape is covered by
    # the per-source tests).
    assert line["pano"]["panorama_id"] == "PID"
    json.dumps(line)  # must be JSON-serializable as written


def test_build_output_line_zero_detections():
    assert main.build_output_line(_result(detections=[]), make_provenance())["detections"] == []


def _results_file(tmp_path, links_per_record):
    path = tmp_path / "results.jsonl"
    lines = []
    for pid, targets in links_per_record.items():
        links = [{"target_gsv_panorama_id": t, "yaw_deg": 0.0, "description": ""} for t in targets]
        lines.append(json.dumps({"pano": {"panorama_id": pid, "links": links}, "detections": []}))
    path.write_text("\n".join(lines) + "\n")
    return path


def test_dangling_link_targets_subtracts_the_cache(tmp_path):
    # A links to B (processed) and X (dangling); B links back to A (processed).
    path = _results_file(tmp_path, {"A": ["B", "X"], "B": ["A"]})
    assert main.dangling_link_targets(path, {"A", "B"}) == {"X"}
    # A cached deterministic skip (e.g. gap-fill target outside the area) stays gone.
    assert main.dangling_link_targets(path, {"A", "B", "X"}) == set()
    # Runs pulled from a cluster have results.jsonl but no cache: the records' own
    # ids must not count as dangling.
    assert main.dangling_link_targets(path, set()) == {"X"}


def test_dangling_link_targets_tolerates_linkless_records(tmp_path):
    # Mapillary records carry links: [] — the phase must be a no-op over them.
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps({"pano": {"panorama_id": "M", "links": []}, "detections": []}) + "\n" +
                    json.dumps({"pano": {"panorama_id": "N"}, "detections": []}) + "\n")
    assert main.dangling_link_targets(path, set()) == set()


def test_dangling_link_targets_skips_truncated_final_line(tmp_path):
    # A run killed mid-write can leave a truncated last line; the intact records
    # must still be read (its own pano is uncached, so the main pass retries it).
    path = _results_file(tmp_path, {"A": ["X"]})
    with open(path, 'a') as f:
        f.write('{"pano": {"panorama_id": "TRUNC", "li')
    assert main.dangling_link_targets(path, set()) == {"X"}


def test_run_position_check_records_the_verdict_and_survives_failure(tmp_path, monkeypatch):
    """Every run ends with the position check (SidewalkWebpage#5361). A failure (no
    network, Overpass down) is recorded and warned about but never fails the run: the
    detections are on disk and send_to_ps.py refuses the file until the check passes."""
    import position_check
    run_dir = tmp_path / "city"
    run_dir.mkdir()
    manifest_path = run_dir / "manifest.json"
    manifest = {"runs": []}

    monkeypatch.setattr(position_check, "run_check", lambda rd: {
        "checked_at": "2026-09-16T00:00:00Z", "results_sha256": "abc", "submitted_field": "sfm",
        "flagged_sequences": ["A"], "both_off_sequences": [], "panos_not_near_a_street": 3})
    assert main.run_position_check(run_dir, manifest_path, manifest)["flagged_sequences"] == ["A"]
    saved = json.load(open(manifest_path))
    assert saved["position_check"] == {"checked_at": "2026-09-16T00:00:00Z", "results_sha256": "abc",
                                       "submitted_field": "sfm", "flagged": 1, "both_off": 0,
                                       "panos_not_near_a_street": 3, "rule": None}

    def boom(rd):
        raise OSError("Overpass query failed on every endpoint")
    monkeypatch.setattr(position_check, "run_check", boom)
    assert main.run_position_check(run_dir, manifest_path, manifest) is None
    failed = json.load(open(manifest_path))["position_check"]
    assert "Overpass" in failed["error"] and "checked_at" in failed

    # The real Overpass failure is a SystemExit (position_check is also a CLI), which
    # `except Exception` would let through and end the run non-zero.
    def overpass_down(rd):
        raise SystemExit("Overpass query failed on every endpoint: HTTP Error 504")
    monkeypatch.setattr(position_check, "run_check", overpass_down)
    assert main.run_position_check(run_dir, manifest_path, manifest) is None
    assert "504" in json.load(open(manifest_path))["position_check"]["error"]

    # Idempotent: a check already pinned to the current results.jsonl (hash + report on
    # disk) is reused, so a no-op resume never rewrites the two git-tracked outputs.
    results = run_dir / "results.jsonl"
    results.write_text("{}\n")
    pinned = {"checked_at": "2026-09-16T01:00:00Z", "results_sha256": position_check.file_sha256(results),
              "rule": position_check.RULE, **{k: v for k, _, v in position_check.RULE_PARAMETERS},
              "submitted_field": None, "flagged_sequences": [], "both_off_sequences": [],
              "panos_not_near_a_street": 0}
    position_check.check_path_for(results).write_text(json.dumps(pinned))
    position_check.report_path_for(results).write_text("<html>")
    calls = []
    monkeypatch.setattr(position_check, "run_check", lambda rd: calls.append(rd) or pinned)
    assert main.run_position_check(run_dir, manifest_path, manifest)["checked_at"] == "2026-09-16T01:00:00Z"
    assert calls == []
    results.write_text("{}\n{}\n")  # the file changed: the check runs again
    main.run_position_check(run_dir, manifest_path, manifest)
    assert calls == [run_dir]
    # ...and so does one pinned to the file but written under a retired verdict rule (#62).
    calls.clear()
    stale = {k: v for k, v in pinned.items() if k != "rule"}
    stale["results_sha256"] = position_check.file_sha256(results)
    position_check.check_path_for(results).write_text(json.dumps(stale))
    main.run_position_check(run_dir, manifest_path, manifest)
    assert calls == [run_dir]
    # ...and one written under the right rule with a knob moved (--threshold 100).
    calls.clear()
    position_check.check_path_for(results).write_text(json.dumps({**stale, "rule": position_check.RULE,
                                                                  **{k: v for k, _, v in position_check.RULE_PARAMETERS},
                                                                  "threshold_m": 100.0}))
    main.run_position_check(run_dir, manifest_path, manifest)
    assert calls == [run_dir]


def test_overpass_outage_is_non_fatal_and_send_to_ps_still_refuses(tmp_path, monkeypatch):
    """The real chain, not a stubbed run_check (PR #157 review): every Overpass mirror
    answers 504 -> fetch_osm_streets raises SystemExit -> main.run_position_check records
    it and returns -> send_to_ps refuses the Mapillary file (fresh run: no check; resume:
    the old check describes a different file). Ctrl-C is never swallowed."""
    import urllib.error
    import position_check
    import send_to_ps
    run_dir = tmp_path / "city"
    run_dir.mkdir()
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"runs": [], "source": "mapillary"}))
    (run_dir / "area.geojson").write_text(json.dumps(
        {"type": "Polygon", "coordinates": [[[0, 0], [0.01, 0], [0.01, 0.01], [0, 0.01], [0, 0]]]}))
    results = run_dir / "results.jsonl"

    def pano_line(pano_id):
        return json.dumps({"pano": {"panorama_id": pano_id, "source": "mapillary",
                                    "lat": 0.005, "lng": 0.005}, "detections": []}) + "\n"
    results.write_text(pano_line("P"))

    def http_504(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 504, "Gateway Timeout", {}, None)
    monkeypatch.setattr(position_check.urllib.request, "urlopen", http_504)
    monkeypatch.setattr(position_check.time, "sleep", lambda s: None)

    assert main.run_position_check(run_dir, manifest_path, json.loads(manifest_path.read_text())) is None
    assert "504" in json.loads(manifest_path.read_text())["position_check"]["error"]
    assert not (run_dir / "osm_streets.json").exists()  # a failed fetch caches nothing
    with pytest.raises(ValueError, match="no position check"):
        send_to_ps.check_position_state(results, position_check.file_sha256(results))

    # Resume: a check pinned to the previous file, one pano appended, Overpass still down.
    position_check.check_path_for(results).write_text(json.dumps({
        "checked_at": "x", "results_sha256": position_check.file_sha256(results),
        "rule": position_check.RULE, **{k: v for k, _, v in position_check.RULE_PARAMETERS},
        "flagged_sequences": [], "both_off_sequences": [], "panos_not_near_a_street": 0}))
    with open(results, "a") as f:
        f.write(pano_line("Q"))
    assert main.run_position_check(run_dir, manifest_path, json.loads(manifest_path.read_text())) is None
    with pytest.raises(ValueError, match="different version"):
        send_to_ps.check_position_state(results, position_check.file_sha256(results))

    def ctrl_c(rd):
        raise KeyboardInterrupt
    monkeypatch.setattr(position_check, "run_check", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        main.run_position_check(run_dir, manifest_path, json.loads(manifest_path.read_text()))


# --- Model provenance (issues #39, #6): resolved from the snapshot, refusing the unknown ---

import pytest  # noqa: E402

import detectors  # noqa: E402

PAPER_MAIN = "606a11956743f7eb328d9207769034752f6191f4"   # HF main since 2026-07-24
UNKNOWN_SHA = "0123456789abcdef0123456789abcdef01234567"


def _snapshot(tmp_path, sha):
    d = tmp_path / "hub" / "models--projectsidewalk--rampnet-model" / "snapshots" / sha
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    return d / "config.json"


def test_provenance_from_snapshot_dir_resolves_the_cache_path(tmp_path):
    """The offline fallback: with no commit hash from transformers, the snapshots/<sha>
    directory the weights were read from IS the revision."""
    prov = detectors.provenance_from_snapshot_dir(_snapshot(tmp_path, PAPER_MAIN))
    assert prov == {
        "model_repo": "projectsidewalk/rampnet-model",
        "model_revision": PAPER_MAIN,
        "model_id": "rampnet-model@606a11956743",
        # PS parses MM-dd-yyyy into a NOT NULL timestamp (ExploreService.submitAiLabelData);
        # the paper weights were trained 2025-08-21, which is the date every live row holds.
        "model_training_date": "08-21-2025",
        "api_version": "1.0.0",
    }
    # The directory alone works too, and a commit hash from transformers takes precedence.
    assert detectors.provenance_from_snapshot_dir(
        _snapshot(tmp_path, "1078bcd6771d63bd845d9fd36042904473e20b07").parent,
        commit_hash=PAPER_MAIN)["model_revision"] == PAPER_MAIN


def test_loaded_model_falls_back_to_the_cache_unless_the_commit_hash_is_a_sha(tmp_path):
    """The detector's wiring: a valid _commit_hash skips the cache lookup; a missing OR
    malformed one (truthy but not 40 hex) must still consult it."""
    cached = _snapshot(tmp_path, PAPER_MAIN)
    lookups = []

    def find():
        lookups.append(1)
        return cached

    assert detectors.provenance_for_loaded_model(PAPER_MAIN, find)["model_revision"] == PAPER_MAIN
    assert lookups == []
    for commit_hash in (None, "", "main", PAPER_MAIN[:12]):
        prov = detectors.provenance_for_loaded_model(commit_hash, find)
        assert prov["model_revision"] == PAPER_MAIN
    assert len(lookups) == 4


def test_model_id_keeps_the_prefix_consumers_match_on():
    model_id = detectors.model_id_for(PAPER_MAIN)
    assert model_id.startswith("rampnet-model") and model_id != "rampnet-model"
    assert model_id.split("@")[1] == PAPER_MAIN[:12]


def test_every_known_revision_is_a_full_sha_with_an_iso_date():
    for sha, row in detectors.KNOWN_REVISIONS.items():
        assert detectors.is_revision(sha)
        assert detectors.ps_training_date(row["training_date"])  # parses as ISO
        assert row["note"]


def test_unknown_revision_refuses_and_names_the_sha_and_the_table(tmp_path):
    with pytest.raises(detectors.ModelProvenanceError) as e:
        detectors.provenance_from_snapshot_dir(_snapshot(tmp_path, UNKNOWN_SHA))
    assert UNKNOWN_SHA in str(e.value) and "KNOWN_REVISIONS" in str(e.value)
    # The override runs, but the date is null — never a stale default that reads as fact.
    prov = detectors.provenance_from_snapshot_dir(None, commit_hash=UNKNOWN_SHA, allow_unknown=True)
    assert prov["model_training_date"] is None
    assert prov["model_id"] == "rampnet-model@0123456789ab"


def test_unresolvable_revision_refuses_even_with_the_override(tmp_path):
    """A plain local folder has no snapshots/<sha>: there is nothing to attribute to, and
    --allow-unknown-model-revision covers an unknown SHA, not a missing one."""
    folder = tmp_path / "my-local-model" / "config.json"
    for commit_hash in (None, "main", PAPER_MAIN[:12]):
        with pytest.raises(detectors.ModelProvenanceError):
            detectors.provenance_from_snapshot_dir(folder, commit_hash=commit_hash, allow_unknown=True)


def test_load_falls_back_to_the_local_cache_when_the_hub_is_unreachable():
    calls = []

    def loader(repo, **kw):
        calls.append(kw)
        if not kw.get("local_files_only"):
            raise OSError("We couldn't connect to 'https://huggingface.co'")
        return "model"

    assert detectors.load_with_offline_fallback(loader, trust_remote_code=True) == "model"
    assert calls == [{"trust_remote_code": True},
                     {"trust_remote_code": True, "local_files_only": True}]

    def always_fails(repo, **kw):
        raise OSError("not in the cache either")
    with pytest.raises(OSError):
        detectors.load_with_offline_fallback(always_fails)


# --- The run directory is bound to one model revision (issue #39) ---

GEOM = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}


def _init(run_dir, provenance):
    return main.load_or_init_run_dir(run_dir, "city.geojson", GEOM, "hash", "gsv",
                                     provenance=provenance)


def test_manifest_records_the_model_and_refuses_a_different_revision(tmp_path):
    run_dir = tmp_path / "city"
    manifest = _init(run_dir, make_provenance())
    assert manifest["model_revision"] == PAPER_MAIN
    assert manifest["model_id"] == "rampnet-model@606a11956743"
    main.record_run(run_dir / "manifest.json", manifest, "t0", 1, 1, 0, 0,
                    provenance=make_provenance())
    assert json.load(open(run_dir / "manifest.json"))["runs"][0]["model"]["model_revision"] == PAPER_MAIN

    _init(run_dir, make_provenance())  # same revision resumes
    other = make_provenance(UNKNOWN_SHA, allow_unknown=True)
    with pytest.raises(SystemExit) as e:
        _init(run_dir, other)
    assert "revision" in str(e.value) and "new --name" in str(e.value)


def test_scan_only_binds_no_model_and_a_later_run_binds_quietly(tmp_path, capsys):
    run_dir = tmp_path / "city"
    assert "model_revision" not in _init(run_dir, None)
    assert _init(run_dir, make_provenance())["model_revision"] == PAPER_MAIN
    assert "predates" not in capsys.readouterr().out
    assert json.load(open(run_dir / "manifest.json"))["model_revision"] == PAPER_MAIN


@pytest.mark.parametrize("edit, why", [
    ({"area_hash": "other"}, "different area geometry"),
    ({"imagery_source": "mapillary"}, "imagery source"),
    ({"detection_storage_floor": 0.2}, "stores detections down to confidence 0.2"),
    ({"drop": "detection_storage_floor"}, "confidence 0.55"),
])
def test_a_run_directory_refuses_another_area_source_or_floor(tmp_path, edit, why):
    """Mistake: appending another area's, provider's or floor's panos to a results.jsonl that
    is submitted as one campaign. A manifest from before the floor was recorded means 0.55."""
    run_dir = tmp_path / "city"
    manifest = {**_init(run_dir, make_provenance()), **edit}
    if "drop" in edit:
        del manifest[manifest.pop("drop")]
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match=why):
        _init(run_dir, make_provenance())


def test_legacy_manifest_resumes_once_with_a_note(tmp_path, capsys):
    """Manifests from before #39 carry the three literals and no revision. Same training
    date = the paper weights, so the run resumes and is bound, and the note prints once."""
    run_dir = tmp_path / "city"
    _init(run_dir, None)
    path = run_dir / "manifest.json"
    legacy = json.load(open(path))
    legacy.update(model_id="rampnet-model", model_training_date="08-21-2025", api_version="1.0.0")
    path.write_text(json.dumps(legacy))

    assert _init(run_dir, make_provenance())["model_revision"] == PAPER_MAIN
    assert "predates model revisions" in capsys.readouterr().out
    saved = json.load(open(path))
    assert saved["legacy_model_provenance"]["model_id"] == "rampnet-model"
    _init(run_dir, make_provenance())
    assert "predates" not in capsys.readouterr().out  # one-time

    # A legacy run whose recorded date differs from the loaded model's is different weights.
    legacy["model_training_date"] = "01-01-2027"
    path.write_text(json.dumps(legacy))
    with pytest.raises(SystemExit):
        _init(run_dir, make_provenance())


def test_unknown_revision_override_is_recorded_in_the_manifest(tmp_path):
    run_dir = tmp_path / "city"
    manifest = _init(run_dir, make_provenance(UNKNOWN_SHA, allow_unknown=True))
    assert manifest["model_training_date"] is None
    assert manifest["unknown_revision_allowed"] is True
    assert "unknown_revision_allowed" not in main.manifest_model_block(make_provenance())


def test_override_run_is_refused_once_its_revision_becomes_known(tmp_path, monkeypatch):
    """A run made under --allow-unknown-model-revision holds null-date records. Once that
    SHA gains a KNOWN_REVISIONS row the loaded provenance has a date, and resuming would
    append dated lines after undated ones from the same weights — refuse, and say to start
    a fresh --name, since the null-date lines already written can never be submitted."""
    run_dir = tmp_path / "city"
    _init(run_dir, make_provenance(UNKNOWN_SHA, allow_unknown=True))
    _init(run_dir, make_provenance(UNKNOWN_SHA, allow_unknown=True))  # still unknown: resumes
    monkeypatch.setitem(detectors.KNOWN_REVISIONS, UNKNOWN_SHA,
                        {"training_date": "2027-01-01", "note": "test row"})
    with pytest.raises(SystemExit) as e:
        _init(run_dir, make_provenance(UNKNOWN_SHA))
    assert "--allow-unknown-model-revision" in str(e.value) and "fresh --name" in str(e.value)
    # Nothing was rewritten: the manifest still shows the override the records were made under.
    saved = json.load(open(run_dir / "manifest.json"))
    assert saved["unknown_revision_allowed"] is True and saved["model_training_date"] is None


def test_a_writing_run_without_provenance_fails_loudly_at_entry(tmp_path):
    """Without provenance every pano's build_output_line would raise a TypeError that
    handle_result swallows as a retryable failure; refuse up front instead. Scan-only
    loads no model and is exempt."""
    with pytest.raises(ValueError, match="provenance is required"):
        main.run_labeler("never-opened.geojson", "city", source=None)
    with pytest.raises(ValueError, match="provenance is required"):
        main.run_gap_fill(None, None, tmp_path)
    # scan_only passes the check: it reaches the (empty) run dir and returns quietly.
    assert main.run_gap_fill(None, None, tmp_path, scan_only=True) is None


def test_scan_only_stays_torch_free():
    """--scan-only must not pay for (or require) torch: main imports the detector lazily,
    and the provenance machinery it now imports eagerly lives in torch-free detectors."""
    import subprocess
    import sys
    code = ("import sys, main, detectors; "
            "bad = [m for m in ('torch', 'transformers', 'detectors.curb_ramp') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code], cwd=str(Path(main.__file__).parent)).returncode == 0


def test_record_camera_heights_tallies_and_alarms_on_missing_depth(tmp_path, capsys):
    results, manifest_path = tmp_path / "results.jsonl", tmp_path / "manifest.json"
    statuses = ["measured"] * 30 + ["unparsed"] * 25 + ["synthetic_ground"] * 5
    results.write_text("".join(json.dumps({"pano": {"camera_height_status": s}}) + "\n"
                               for s in statuses), encoding="utf-8")
    manifest = {}
    main.record_camera_heights(results, manifest_path, manifest)
    assert manifest["camera_height"] == {"measured": 30, "synthetic_ground": 5, "unparsed": 25}
    assert json.loads(manifest_path.read_text())["camera_height"]["unparsed"] == 25
    assert "no usable depth payload" in capsys.readouterr().out


# --- GeoJSON input normalization (issue #7) --------------------------------------------

SQUARE = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}
FAR_SQUARE = {"type": "Polygon", "coordinates": [[[5, 5], [6, 5], [6, 6], [5, 6], [5, 5]]]}


def _feature(geometry):
    return {"type": "Feature", "properties": {"name": "x"}, "geometry": geometry}


def _hash_of(data):
    return main.get_geojson_hash(main.extract_geometry(data)[0])


def test_bare_feature_and_single_feature_collection_hash_alike():
    # Wrapping or unwrapping the same polygon must bind to the same run directory,
    # and the bare case must hash exactly as it did before #7 (no run forks).
    bare = _hash_of(SQUARE)
    assert bare == main.get_geojson_hash(SQUARE)
    assert _hash_of(_feature(SQUARE)) == bare
    assert _hash_of({"type": "FeatureCollection", "features": [_feature(SQUARE)]}) == bare
    assert main.extract_geometry(_feature(SQUARE))[1] == "Feature"


def test_committed_area_hash_survives_a_feature_wrapper(tmp_path):
    # The same check on a real file loaded the way run_labeler loads it.
    import geojson
    from pathlib import Path
    src = Path(__file__).resolve().parent.parent / "example_geojson" / "richmond.geojson"
    bare = json.loads(src.read_text())
    wrapped = tmp_path / "wrapped.geojson"
    wrapped.write_text(json.dumps({"type": "FeatureCollection", "features": [_feature(bare)]}))
    with open(src) as f:
        bare_hash = main.get_geojson_hash(main.extract_geometry(geojson.load(f))[0])
    with open(wrapped) as f:
        wrapped_hash = main.get_geojson_hash(main.extract_geometry(geojson.load(f))[0])
    assert wrapped_hash == bare_hash


def test_multi_feature_collection_dissolves_to_one_multipolygon(capsys):
    geometry, input_type = main.extract_geometry(
        {"type": "FeatureCollection", "features": [_feature(SQUARE), _feature(FAR_SQUARE)]})
    assert input_type == "FeatureCollection"
    assert geometry["type"] == "MultiPolygon"
    assert len(geometry["coordinates"]) == 2
    assert main.shape(geometry).area == 2.0
    json.dumps(geometry)                          # plain lists, storable as area.geojson
    assert "dissolved" in capsys.readouterr().out


def test_touching_features_dissolve_to_a_multipolygon_not_a_polygon():
    right = {"type": "Polygon", "coordinates": [[[1, 0], [2, 0], [2, 1], [1, 1], [1, 0]]]}
    geometry, _ = main.extract_geometry(
        {"type": "FeatureCollection", "features": [_feature(SQUARE), _feature(right)]})
    assert geometry["type"] == "MultiPolygon" and len(geometry["coordinates"]) == 1


@pytest.mark.parametrize("data, found", [
    (_feature({"type": "Point", "coordinates": [0, 0]}), "Point"),
    ({"type": "GeometryCollection", "geometries": [SQUARE]}, "GeometryCollection"),
    ({"type": "FeatureCollection", "features": []}, "no features"),
    (_feature(None), "empty"),
])
def test_non_polygonal_input_is_refused_naming_what_was_found(data, found):
    with pytest.raises(ValueError, match=found):
        main.extract_geometry(data)


def test_manifest_records_input_type_and_area_geojson_stays_bare(tmp_path):
    geometry, input_type = main.extract_geometry(_feature(SQUARE))
    manifest = main.load_or_init_run_dir(tmp_path / "run", "in.geojson", geometry,
                                         main.get_geojson_hash(geometry), "gsv",
                                         input_geojson_type=input_type)
    assert manifest["input_geojson_type"] == "Feature"
    assert json.loads((tmp_path / "run" / "area.geojson").read_text())["type"] == "Polygon"


def test_committed_run_area_hash_still_reproduces_from_its_area_geojson():
    # Backward compatibility pinned against REAL data, not new code against new code:
    # paterson's manifest was written before #7, and a resume re-hashes whatever file it
    # is pointed at, so the committed area.geojson must still produce the committed hash.
    import geojson
    from pathlib import Path
    run_dir = Path(__file__).resolve().parent.parent / "runs" / "paterson"
    recorded = json.loads((run_dir / "manifest.json").read_text())["area_hash"]
    assert recorded == "7a3e679281f6318a8d7d152d131307d7d76efdec6f247dbce318f56b52ca8cb4"
    with open(run_dir / "area.geojson") as f:
        geometry, input_type = main.extract_geometry(geojson.load(f))
    assert input_type == "Polygon"
    assert main.get_geojson_hash(geometry) == recorded


def test_dissolved_area_resumes_from_its_own_area_geojson(tmp_path, capsys):
    # unary_union computes new vertices at full float precision (here where the two
    # squares' edges cross, x=1, y=0.5555555...), while geojson.load rounds to 6
    # decimals. The dissolved geometry must already be rounded, or the area.geojson a run
    # stores could never re-hash to the manifest's area_hash and a resume would be refused.
    import geojson
    tilted = {"type": "Polygon", "coordinates": [[[0.3, 0.123457], [1.7, 0.987654],
                                                  [1.7, 1.5], [0.3, 1.5], [0.3, 0.123457]]]}
    collection = geojson.loads(json.dumps(
        {"type": "FeatureCollection", "features": [_feature(SQUARE), _feature(tilted)]}))
    geometry, _ = main.extract_geometry(collection)
    area_hash = main.get_geojson_hash(geometry)
    main.load_or_init_run_dir(tmp_path / "run", "in.geojson", geometry, area_hash, "gsv",
                              input_geojson_type="FeatureCollection")
    with open(tmp_path / "run" / "area.geojson") as f:
        reloaded, input_type = main.extract_geometry(geojson.load(f))
    assert input_type == "MultiPolygon"
    assert main.get_geojson_hash(reloaded) == area_hash


def test_invalid_features_are_refused_cleanly_not_with_a_geos_traceback(tmp_path):
    # A self-intersecting ("bowtie") part makes unary_union throw a GEOS
    # TopologyException; it must surface as the same clean ValueError / sys.exit.
    bowtie = {"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]}
    overlapping = {"type": "Polygon",
                   "coordinates": [[[0.5, 0], [2, 0], [2, 2], [0.5, 2], [0.5, 0]]]}
    data = {"type": "FeatureCollection", "features": [_feature(bowtie), _feature(overlapping)]}
    with pytest.raises(ValueError, match="could not be dissolved"):
        main.extract_geometry(data)
    path = tmp_path / "bad.geojson"
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as exc:
        main.run_labeler(str(path), "bad", source=None, scan_only=True)
    assert "could not be dissolved" in str(exc.value.code)


def test_each_result_is_on_disk_when_its_pano_is_done(tmp_path):
    """Mistake: a record or a cache line left in a buffer. A killed run then has cached panos
    with no record (never sent), or records with no cache line (processed and sent twice)."""
    cache, jsonl = tmp_path / "already_processed.txt", tmp_path / "results.jsonl"
    with open(cache, "w") as f_cache, open(jsonl, "w") as f_jsonl:
        for n, result in enumerate([_result(status="success", pano_id="p1"),
                                    {"status": "skipped", "pano_id": "p2"}], 1):
            main.handle_result(result, f_cache, f_jsonl, make_provenance())
            assert cache.read_text().split() == ["p1", "p2"][:n]
            assert len(jsonl.read_text().splitlines()) == 1


def _fake_run(tmp_path, monkeypatch, links, down=()):
    """main.run_labeler over a fake source whose tiles list A, B and F: `links` = {pano: its link
    targets}, and any other id is a skip. Returns (run, fetched, checked): run(**kw) gives (the
    panos in results.jsonl, the cached ids, the manifest); the lists log fetches and position
    checks."""
    monkeypatch.chdir(tmp_path)
    area = tmp_path / "a.geojson"
    area.write_text(json.dumps({"type": "Polygon", "coordinates": [
        [[0, 0], [0.001, 0], [0.001, 0.001], [0, 0.001], [0, 0]]]}))
    fetched, checked = [], []

    def fetch(pano_id):
        fetched.append(pano_id)
        if pano_id in down:
            return {"status": "failure", "reason": "timeout"}
        if pano_id not in links:
            return {"status": "skipped", "reason": "indoor, or outside the area"}
        return {"status": "success", "image": None, "pano": dict(
            _result()["pano"], panorama_id=pano_id,
            links=[{"target_gsv_panorama_id": t, "yaw_deg": 0.0} for t in links[pano_id]])}
    source = SimpleNamespace(
        NAME="gsv", COVERAGE_TILE_ZOOM=17,
        fetch_panos_for_tile=lambda x, y, shape: {p: (0.0005, 0.0005) for p in ("A", "B", "F")},
        fetch_pano=lambda pano_id, lat, lon: fetch(pano_id),
        fetch_pano_by_id=lambda pano_id, shape: fetch(pano_id))
    detector = SimpleNamespace(detect=lambda image: [(0.5, 0.6, 0.9)], decode="gaussian",
                               border="keep")
    monkeypatch.setattr(main, "_loaded_detectors", lambda: {"CurbRamp": detector})
    monkeypatch.setattr(main, "run_position_check", lambda *a: checked.append(a[0].name))

    def run(**kw):
        fetched.clear()
        main.run_labeler(str(area), "r", source, provenance=make_provenance(),
                         decode="gaussian", border="keep", **kw)
        lines = (tmp_path / "runs/r/results.jsonl").read_text().splitlines()
        cached = (tmp_path / "runs/r/already_processed.txt").read_text().split()
        manifest = json.loads((tmp_path / "runs/r/manifest.json").read_text())
        return ([json.loads(line)["pano"]["panorama_id"] for line in lines], sorted(cached),
                manifest)
    return run, fetched, checked


def test_a_run_writes_each_pano_once_and_retries_only_failures(tmp_path, monkeypatch):
    """The whole loop: scan, detect, gap fill, manifest, resume. Mistakes: a skip or a finished
    pano processed again (a second record is a second set of labels), a failure cached as done,
    a gap fill that stops after one round, and a run whose decode, border or area is not bound
    to its directory."""
    down = {"F"}
    run, fetched, checked = _fake_run(
        tmp_path, monkeypatch, {"A": ["G", "OUT"], "G": ["H"], "H": ["A"], "F": []}, down)
    panos, cached, manifest = run()
    assert (panos, sorted(fetched)) == (["A", "G", "H"], ["A", "B", "F", "G", "H", "OUT"])
    assert cached == ["A", "B", "G", "H", "OUT"]
    assert (manifest["detection_decode"], manifest["detection_border"]) == ("gaussian", "keep")
    main_pass, gap_fill = manifest["runs"]
    assert (main_pass["processed"], main_pass["skipped"], main_pass["failed"]) == (1, 1, 1)
    assert (gap_fill["processed"], gap_fill["skipped"], gap_fill["failed"]) == (2, 1, 0)
    assert gap_fill["phase"] == "gap_fill" and checked == ["r"]

    down.clear()
    panos, cached, _ = run()
    assert (panos, fetched) == (["A", "G", "H", "F"], ["F"])
    assert run()[0] == panos and fetched == []                   # nothing left
    assert checked == ["r"] * 3

    area = tmp_path / "a.geojson"
    area.write_text(area.read_text().replace("0.001", "0.002"))  # another area, the same name
    with pytest.raises(SystemExit, match="different area geometry"):
        run()


def test_the_gap_fill_flags_do_what_they_say(tmp_path, monkeypatch):
    """Mistakes: a scan that fetches, a --limit the gap fill ignores, --no-gap-fill that fills
    anyway, and a position check run after --no-position-check."""
    down = set()
    run, fetched, checked = _fake_run(
        tmp_path, monkeypatch, {"A": ["J", "K"], "J": [], "K": [], "F": []}, down)
    panos = run(gap_fill=False, check_positions=False)[0]
    assert sorted(panos) == ["A", "F"] and checked == []
    results = tmp_path / "runs/r/results.jsonl"
    whole = results.read_bytes()
    results.write_bytes(whole + b'{"pano": {"pan')              # a scan repairs nothing
    for flags in ({}, {"gap_fill_only": True}):
        with pytest.raises(json.JSONDecodeError):               # `run` reads the torn line
            run(scan_only=True, **flags)
        assert results.read_bytes() == whole + b'{"pano": {"pan'
    results.write_bytes(whole)
    assert run(gap_fill_only=True, scan_only=True)[0] == panos and fetched == []
    assert run(gap_fill_only=True, limit=1)[0] == panos + ["J"] and fetched == ["J"]
    assert checked == ["r"]
    down.add("K")                       # so a pass that should not run would find work to do
    assert run(gap_fill_only=True, check_positions=False)[0] == panos + ["J"]
    assert fetched == ["K"] and checked == ["r"]


def test_handle_result_logs_and_caches_a_skip_but_not_a_failure(tmp_path, capsys):
    # A skip is cached forever, so it is logged with its reason: a skip that should have been
    # a retryable failure (#127) is otherwise invisible in a run's output.
    cache, jsonl = tmp_path / "already_processed.txt", tmp_path / "results.jsonl"
    with open(cache, "w") as f_cache, open(jsonl, "w") as f_jsonl:
        outcome = main.handle_result(
            {"status": "skipped", "pano_id": "p1", "reason": "Undecodable image bytes"},
            f_cache, f_jsonl, make_provenance())
        assert outcome == "skipped"
        out = capsys.readouterr().out
        assert "p1" in out and "Undecodable image bytes" in out

        outcome = main.handle_result(
            {"status": "failure", "pano_id": "p2", "reason": "Image download failed"},
            f_cache, f_jsonl, make_provenance())
        assert outcome == "failed"
        out = capsys.readouterr().out
        assert "p2" in out and "Will retry" in out
    assert cache.read_text().splitlines() == ["p1"]
    assert jsonl.read_text() == ""


def test_a_resume_counts_the_panos_already_in_results_jsonl(tmp_path, monkeypatch):
    """Mistake: resuming from already_processed.txt alone. The file is gitignored and written
    after the record, so a lost cache or a crash between the two processed those panos again
    and wrote each to results.jsonl twice, which send_to_ps.py then sent twice."""
    monkeypatch.chdir(tmp_path)
    area = tmp_path / "a.geojson"
    area.write_text(json.dumps({"type": "Polygon", "coordinates": [
        [[0, 0], [0.001, 0], [0.001, 0.001], [0, 0.001], [0, 0]]]}))
    source = SimpleNamespace(NAME="gsv", COVERAGE_TILE_ZOOM=17, fetch_panos_for_tile=(
        lambda x, y, shape: {pid: (0.0005, 0.0005) for pid in ("A", "B", "C")}))
    fetched = []

    def process(source, pano_id, lat, lon):
        fetched.append(pano_id)
        return _result(pano_id=pano_id, pano=dict(
            _result()["pano"], panorama_id=pano_id), status="success")
    monkeypatch.setattr(main, "process_pano", process)

    def run():
        main.run_labeler(str(area), "r", source, provenance=make_provenance(), gap_fill=False,
                         check_positions=False)
    run()
    assert sorted(fetched) == ["A", "B", "C"]
    results = tmp_path / "runs" / "r" / "results.jsonl"
    (tmp_path / "runs" / "r" / "already_processed.txt").write_text("A\n")
    lines = results.read_text().splitlines()
    kept = [l for l in lines if json.loads(l)["pano"]["panorama_id"] != "C"]
    results.write_text("\n".join(kept) + '\n{"pano": {"panorama_id": "C"')   # B uncached, C torn
    run()
    assert fetched[3:] == ["C"]
    assert [json.loads(l)["pano"]["panorama_id"] for l in results.read_text().splitlines()][-1] == "C"


@pytest.mark.parametrize("torn", ["cut", "whole"])
def test_a_resume_never_writes_onto_a_line_a_kill_cut_short(tmp_path, capsys, torn):
    """Mistake: appending the next record to a line with no newline. That record was then cached
    and unreadable: its pano was never retried and its labels never sent. A scan writes nothing."""
    results, cache = tmp_path / "results.jsonl", tmp_path / "already_processed.txt"
    lines = [json.dumps({"pano": {"panorama_id": p}, "note": "\u00e9"},
                        ensure_ascii=False).encode() for p in "ABC"]
    tail = lines[1] if torn == "whole" else lines[1][:-3]      # -3: mid-character
    results.write_bytes(lines[0] + b"\n" + tail)
    held = {"A", "B"} if torn == "whole" else {"A"}
    assert main.resume_ids(cache, results, repair=False) == held
    assert results.read_bytes() == lines[0] + b"\n" + tail

    assert main.resume_ids(cache, results) == held
    said = capsys.readouterr().out
    assert ("cut its" in said) == (torn == "cut") and ("ended it" in said) == (torn == "whole")
    with open(results, "ab") as f:
        f.write(lines[2] + b"\n")
    kept = lines if torn == "whole" else [lines[0], lines[2]]
    assert results.read_bytes() == b"".join(l + b"\n" for l in kept)
    before = results.read_bytes()
    assert main.resume_ids(cache, results) == held | {"C"} and results.read_bytes() == before

    results.write_bytes(before + b'{"other": 1}')               # readable, so not a torn line
    main.resume_ids(cache, results)
    assert results.read_bytes() == before + b'{"other": 1}\n'
