"""Unit tests for send_to_ps.py's record transform, endpoint guard and resume sidecar."""
import hashlib
import inspect
import json
import re
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import detectors
import main
import position_check
import send_to_ps
from conftest import make_process_result, make_provenance


def _record(detections, pano_id="PID"):
    return {
        "detections": detections,
        "label_type": "CurbRamp",
        "model_id": "rampnet-model",
        "pano": {"panorama_id": pano_id, "width": 16384, "height": 8192},
    }


def test_transform_record_pixel_conversion():
    payload = send_to_ps.transform_record(
        _record([{"x_normalized": 0.5, "y_normalized": 0.25, "confidence": 0.91}]))
    assert payload["labels"] == [{"pano_x": 8192, "pano_y": 2048, "confidence": 0.91}]
    # The normalized-coordinate key must not survive the transform.
    assert "detections" not in payload
    # Everything else passes through untouched.
    assert payload["label_type"] == "CurbRamp"
    assert payload["pano"]["pano_id"] == "PID"


def test_transform_record_rounds_to_int_pixels():
    payload = send_to_ps.transform_record(
        _record([{"x_normalized": 0.333333, "y_normalized": 0.666666, "confidence": 0.6}]))
    label = payload["labels"][0]
    assert isinstance(label["pano_x"], int) and isinstance(label["pano_y"], int)
    assert label["pano_x"] == round(0.333333 * 16384)


def test_transform_record_wraps_x_at_the_seam():
    # A sub-cell decode under --border wrap can store x just below 1.0, and refine_peaks'
    # float % can return exactly 1.0; both must map to column 0, never to width (one past
    # the last column). Argmax x stays unchanged.
    payload = send_to_ps.transform_record(_record([
        {"x_normalized": 0.99998, "y_normalized": 0.5, "confidence": 0.6},
        {"x_normalized": 1.0, "y_normalized": 0.5, "confidence": 0.6},
        {"x_normalized": 1023 / 1024, "y_normalized": 0.5, "confidence": 0.6}]))
    xs = [label["pano_x"] for label in payload["labels"]]
    assert xs == [0, 0, 16368]


@pytest.mark.parametrize("width", [16384, 13312, 8192])
def test_ps_pixel_wraps_x_at_the_seam(width):
    assert detectors.ps_pixel(0.99998, 0.5, width, width // 2)[0] == 0
    assert detectors.ps_pixel(1.0, 0.5, width, width // 2)[0] == 0
    assert detectors.ps_pixel(1023 / 1024, 0.5, width, width // 2)[0] == width - width // 1024
    assert detectors.ps_pixel(0.0, 0.5, width, width // 2)[0] == 0


@pytest.mark.parametrize("height", [257, 512, 2048, 6656, 8192])
def test_ps_pixel_y_is_neither_wrapped_nor_past_the_last_row(height):
    # The highest y either decode can store (argmax 511/512, gaussian 507.5/512; pinned on
    # the real decoder in tests/test_border_wrap.py) stays below height for height > 256.
    for y in (511 / 512, 507.5 / 512):
        assert detectors.ps_pixel(0.5, y, 2 * height, height)[1] < height
    # The poles are not adjacent: y is never taken modulo height.
    assert detectors.ps_pixel(0.5, 1.0, 2 * height, height)[1] == height


def test_transform_record_zero_detections():
    payload = send_to_ps.transform_record(_record([]))
    assert payload["labels"] == [] and "detections" not in payload


def test_transform_record_filters_below_operational_confidence():
    """results.jsonl stores candidate peaks below the operational threshold (the
    storage floor, issue #27); only operational detections may become PS labels.
    A detection exactly at the threshold is kept (>=, not >)."""
    payload = send_to_ps.transform_record(_record([
        {"x_normalized": 0.5, "y_normalized": 0.25, "confidence": 0.91},
        {"x_normalized": 0.25, "y_normalized": 0.75, "confidence": 0.55},
        {"x_normalized": 0.1, "y_normalized": 0.75, "confidence": 0.2},
    ]))
    assert [label["confidence"] for label in payload["labels"]] == [0.91, 0.55]


def test_transform_record_all_subthreshold_still_submits_empty():
    """A pano whose stored peaks are all sub-threshold is still a processed pano: it
    must submit with empty labels ('checked, nothing found'), never be dropped."""
    payload = send_to_ps.transform_record(
        _record([{"x_normalized": 0.5, "y_normalized": 0.25, "confidence": 0.2}]))
    assert payload["labels"] == [] and "detections" not in payload


def test_transform_record_min_confidence_is_a_knob():
    record = _record([{"x_normalized": 0.5, "y_normalized": 0.25, "confidence": 0.2}])
    assert len(send_to_ps.transform_record(record, min_confidence=0)["labels"]) == 1


def test_transform_record_does_not_mutate_input():
    record = _record([{"x_normalized": 0.5, "y_normalized": 0.5, "confidence": 0.7}])
    send_to_ps.transform_record(record)
    assert "detections" in record and "labels" not in record
    assert "panorama_id" in record["pano"] and "pano_id" not in record["pano"]


def test_transform_pano_maps_legacy_fields_to_ps_reader():
    """The server's PanoSubmission reader expects pano_id, an enum source, and
    target_pano_id links; legacy Stage-1 records carry streetlevel-flavored names."""
    pano = send_to_ps.transform_pano({
        "panorama_id": "PID",
        "source": "launch",  # raw streetlevel source string, not a pano_source enum value
        "links": [{"target_gsv_panorama_id": "NEXT", "yaw_deg": 12.5, "description": ""}],
    })
    assert pano["pano_id"] == "PID" and "panorama_id" not in pano
    assert pano["source"] == "gsv"
    assert pano["links"] == [{"target_pano_id": "NEXT", "yaw_deg": 12.5, "description": ""}]
    # history is a required (possibly empty) array server-side.
    assert pano["history"] == []


def test_transform_pano_forwards_non_gsv_provenance():
    """Mapillary/Panoramax source_metadata is the provider's provenance document and is
    sent as-is (PS stores it verbatim); keys the reader does not name are forwarded and
    ignored server-side, so nothing may quietly strip them either."""
    pano = send_to_ps.transform_pano({
        "panorama_id": "123456789",
        "source": "mapillary",
        "camera_make": "GoPro",
        "sequence_id": "seq-1",
        "source_metadata": {"make": "GoPro", "camera_parameters": [0.4, 0.0, 0.0]},
    })
    assert pano["source_metadata"] == {"make": "GoPro", "camera_parameters": [0.4, 0.0, 0.0]}
    assert pano["camera_make"] == "GoPro" and pano["sequence_id"] == "seq-1"


GSV_SUBMITTED_KEYS = [*send_to_ps.PS_GSV_SOURCE_METADATA_KEYS, "source_detail"]


def test_gsv_source_metadata_is_the_allow_list_plus_the_source_string():
    """Issue #23: PS stores source_metadata verbatim, so a GSV pano sends only its imagery
    provenance plus the streetlevel source string -- the top-level source_detail is not
    read by PS, so the string has to travel inside the blob. A legacy record (no
    source_metadata at all) gets the same keys, None except its source string."""
    from sources import gsv
    from test_sources_gsv import _full_streetlevel_metadata
    record = json.loads(json.dumps(
        gsv.build_pano_record("PID", 44.05, -121.31, _full_streetlevel_metadata())))
    sm = send_to_ps.transform_pano(record)["source_metadata"]
    assert list(sm) == GSV_SUBMITTED_KEYS
    assert sm["source_detail"] == "launch"
    assert (sm["uploader"], sm["elevation"], sm["country_code"]) == ("Google", 1103.5, "US")
    assert sm["upload_date"] == {"year": 2021, "month": 7, "day": 2, "hour": 13}

    legacy = send_to_ps.transform_pano({"panorama_id": "OLD", "source": "scout"})
    assert list(legacy["source_metadata"]) == GSV_SUBMITTED_KEYS
    assert legacy["source_metadata"]["source_detail"] == "scout"
    assert all(legacy["source_metadata"][k] is None
               for k in send_to_ps.PS_GSV_SOURCE_METADATA_KEYS)


def test_bulky_gsv_context_stays_in_the_jsonl():
    """A pano beside a busy street can carry thousands of places. They stay whole in the
    results.jsonl record and are not submitted: the payload's blob stays small, where
    the full projection would have been over PS's 64 KB cap."""
    from sources import gsv
    from test_sources_gsv import _full_streetlevel_metadata
    metadata = _full_streetlevel_metadata()
    metadata.places = metadata.places * 2000
    line = json.dumps(gsv.build_pano_record("PID", 44.05, -121.31, metadata))
    record = json.loads(line)
    assert len(record["source_metadata"]["places"]) == 2000
    assert send_to_ps.source_metadata_bytes(record) > send_to_ps.PS_MAX_SOURCE_METADATA_BYTES
    pano = send_to_ps.transform_pano(record)
    assert "places" not in pano["source_metadata"]
    assert send_to_ps.source_metadata_bytes(pano) < 1024
    assert len(json.loads(line)["source_metadata"]["places"]) == 2000  # input untouched


@pytest.mark.parametrize("source, expected", [
    ("mapillary", "mapillary"),
    ("panoramax", "panoramax"),   # ahead of the server's enum: rejected there, never relabeled here
    ("launch", "gsv"),            # legacy raw streetlevel string
])
def test_transform_pano_source_enum(source, expected):
    assert send_to_ps.transform_pano({"pano_id": "x", "source": source})["source"] == expected


def test_transform_pano_keeps_the_streetlevel_source_string():
    """Issue #23: the enum coercion PS needs must not destroy 'launch'/'scout'/'photos'.
    A new GSV record already carries source_detail; a legacy one gets it filled from the
    pre-coercion value; an enum source is not relabeled and gains nothing."""
    new = send_to_ps.transform_pano({"pano_id": "x", "source": "launch",
                                     "source_detail": "launch"})
    assert (new["source"], new["source_detail"]) == ("gsv", "launch")
    legacy = send_to_ps.transform_pano({"pano_id": "x", "source": "scout"})
    assert (legacy["source"], legacy["source_detail"]) == ("gsv", "scout")
    # An existing source_detail is authoritative, never overwritten.
    kept = send_to_ps.transform_pano({"pano_id": "x", "source": "launch",
                                      "source_detail": "photos:street_view_android"})
    assert kept["source_detail"] == "photos:street_view_android"
    assert "source_detail" not in send_to_ps.transform_pano({"pano_id": "x",
                                                             "source": "mapillary"})
    assert "source_detail" not in send_to_ps.transform_pano({"pano_id": "x"})


def test_transform_pano_passes_through_canonical_fields():
    pano = send_to_ps.transform_pano({
        "pano_id": "123456789",
        "source": "mapillary",
        "links": [],
        "history": [{"pano_id": "OLD", "date": "2019-08"}],
    })
    assert pano["pano_id"] == "123456789"
    assert pano["source"] == "mapillary"
    assert pano["history"] == [{"pano_id": "OLD", "date": "2019-08"}]


def test_transform_accepts_real_stage1_records():
    """Producer→consumer contract: feed transform_record an actual build_output_line
    record (round-tripped through JSON like the JSONL file), so a key rename or
    reshape on either side fails here instead of at submission time."""
    record = json.loads(json.dumps(main.build_output_line(make_process_result(), make_provenance())))
    payload = send_to_ps.transform_record(record)
    # 0.5 * 16384, 0.25 * 8192 — dimensions come from the record's own pano block.
    assert payload["labels"] == [{"pano_x": 8192, "pano_y": 2048, "confidence": 0.9}]
    assert "detections" not in payload
    assert payload["label_type"] == "CurbRamp"
    # The pano block must come out in the shape the PS reader accepts.
    pano = payload["pano"]
    assert pano["pano_id"] == "PID" and "panorama_id" not in pano
    assert pano["source"] in send_to_ps.PS_PANO_SOURCES
    # ...with the streetlevel string and the provenance projection riding along (#23).
    assert (pano["source"], pano["source_detail"]) == ("gsv", "launch")
    assert isinstance(pano["source_metadata"], dict)
    assert isinstance(pano["links"], list) and isinstance(pano["history"], list)
    assert all("target_pano_id" in link for link in pano["links"])


def test_transform_passes_provenance_through_and_legacy_records_still_submit():
    """Issue #39: model_repo/model_revision ride along untouched (PS's reader ignores keys it
    doesn't name), the three keys PS stores keep their names, and a legacy record with the
    old literal and no revision transforms exactly as before."""
    record = json.loads(json.dumps(main.build_output_line(make_process_result(), make_provenance())))
    payload = send_to_ps.transform_record(record)
    for key in ("model_id", "model_training_date", "api_version", "model_repo", "model_revision"):
        assert payload[key] == record[key]
    legacy = dict(_record([]), model_training_date="08-21-2025", api_version="1.0.0")
    payload = send_to_ps.transform_record(legacy)
    assert payload["model_id"] == "rampnet-model" and "model_revision" not in payload


def test_unknown_provenance_file_is_refused_before_any_post(tmp_path, monkeypatch):
    unknown = make_provenance("0123456789abcdef0123456789abcdef01234567", allow_unknown=True)
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps(main.build_output_line(make_process_result(), unknown)) + "\n")
    sent = _capture_posts(monkeypatch)
    with pytest.raises(ValueError, match="KNOWN_REVISIONS"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []
    send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True)  # a dry run still previews it
    assert sent == []


def test_null_date_refusal_names_every_revision_and_stays_true_once_known(tmp_path, monkeypatch):
    """Every null-date revision in the file is named (not just the last one read), and the
    message does not claim the SHA is missing from KNOWN_REVISIONS — it may have been added
    since, and the records are still undated."""
    shas = ["0123456789abcdef0123456789abcdef01234567", "fedcba9876543210fedcba9876543210fedcba98"]
    path = tmp_path / "results.jsonl"
    lines = [main.build_output_line(make_process_result(), make_provenance(sha, allow_unknown=True))
             for sha in (shas[0], shas[1], shas[0])]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    with pytest.raises(ValueError) as e:
        send_to_ps.check_model_provenance(path)
    message = str(e.value)
    assert message.startswith("3 record(s)")
    assert shas[0] in message and shas[1] in message
    assert "written without a training date (run made under --allow-unknown-model-revision)" in message
    assert "is not in" not in message


def test_load_submitted_lines(tmp_path):
    assert send_to_ps.load_submitted_lines(tmp_path / "missing") == set()
    sidecar = tmp_path / "r.jsonl.submitted"
    sidecar.write_text("1\n3\n\n3\n")
    assert send_to_ps.load_submitted_lines(sidecar) == {1, 3}


# --- Endpoint security guard (issue #9) -------------------------------------------------
#
# PS's internal API key is a shared server secret, so a mistyped --endpoint that drops the
# 's' must fail loudly rather than leak it to every hop in between.

@pytest.mark.parametrize("url", [
    "https://sidewalk-richmond.cs.washington.edu/ai/submitLabelsOnPano",
    "http://localhost:9000/ai/submitLabelsOnPano",
    "http://127.0.0.1:9000/ai/submitLabelsOnPano",
    "http://[::1]:9000/ai/submitLabelsOnPano",
    "http://0.0.0.0:9000/ai/submitLabelsOnPano",   # the bind address of a local dev server
])
def test_check_endpoint_security_allows_https_and_loopback(url):
    send_to_ps.check_endpoint_security(url, "SECRET")


@pytest.mark.parametrize("url", [
    "http://sidewalk-richmond.cs.washington.edu/ai/submitLabelsOnPano",  # the typo that matters
    "http://192.168.1.50:9000/ai/submitLabelsOnPano",                    # LAN is still the wire
    "ftp://sidewalk-richmond.cs.washington.edu/ai/submitLabelsOnPano",   # only https is trusted
])
def test_check_endpoint_security_refuses_cleartext_key(url):
    with pytest.raises(ValueError, match="cleartext"):
        send_to_ps.check_endpoint_security(url, "SECRET")


def test_check_endpoint_security_ignores_plain_http_without_a_key():
    """No key, nothing to protect: deployments that don't require auth stay submittable."""
    send_to_ps.check_endpoint_security("http://example.org/ai/submitLabelsOnPano", None)


def test_error_message_never_echoes_the_key():
    with pytest.raises(ValueError) as excinfo:
        send_to_ps.check_endpoint_security("http://example.org/ai/submitLabelsOnPano", "SECRET")
    assert "SECRET" not in str(excinfo.value)


# --- Staged submission (--limit) --------------------------------------------------------

def _jsonl(tmp_path, count):
    path = tmp_path / "results.jsonl"
    path.write_text("".join(
        json.dumps(_record([{"x_normalized": 0.5, "y_normalized": 0.5, "confidence": 0.9}],
                           pano_id=f"PID{i}")) + "\n"
        for i in range(1, count + 1)))
    return path


def _capture_posts(monkeypatch):
    """Record every payload that would be POSTed, and hand back a stand-in for requests'
    Response — truthy, and carrying the attributes a caller might come to inspect, so a
    later `response.status_code` check doesn't silently break these tests."""
    sent = []
    ok = SimpleNamespace(status_code=200, ok=True, text="")
    monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk",
                        lambda payload, url, key=None: sent.append(payload) or ok)
    return sent


def test_limit_caps_records_submitted_and_resumes(tmp_path, monkeypatch):
    """The first-submission checklist is 'send 2-3, look at them in Validate, then the
    rest'. Successive capped runs must walk the file rather than resend the same head."""
    path = _jsonl(tmp_path, 10)
    sent = _capture_posts(monkeypatch)

    send_to_ps.process_jsonl_file(str(path), "https://ps.example/ai", limit=3)
    assert len(sent) == 3
    assert send_to_ps.load_submitted_lines(tmp_path / "results.jsonl.submitted") == {1, 2, 3}

    send_to_ps.process_jsonl_file(str(path), "https://ps.example/ai", limit=3)
    assert len(sent) == 6
    assert send_to_ps.load_submitted_lines(tmp_path / "results.jsonl.submitted") == set(range(1, 7))


def test_no_limit_submits_everything(tmp_path, monkeypatch):
    path = _jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), "https://ps.example/ai")
    assert len(sent) == 4


def test_submission_refuses_a_cleartext_remote_endpoint(tmp_path, monkeypatch):
    """The guard must fire before any request is made, not after the first leak."""
    path = _jsonl(tmp_path, 2)
    sent = _capture_posts(monkeypatch)
    with pytest.raises(ValueError):
        send_to_ps.process_jsonl_file(str(path), "http://ps.example/ai", api_key="SECRET")
    assert sent == []


def test_dry_run_is_exempt_from_the_endpoint_guard(tmp_path, capsys):
    """A dry run sends nothing, so it must stay usable for previewing a payload against
    whatever URL is at hand."""
    path = _jsonl(tmp_path, 2)
    send_to_ps.process_jsonl_file(str(path), "http://ps.example/ai", api_key="SECRET",
                                  dry_run=True, limit=1)
    assert "SECRET" not in capsys.readouterr().out
    # A dry run records nothing, so it never creates the resume sidecar.
    assert not (tmp_path / "results.jsonl.submitted").exists()


TEST = "https://ps-test.example/ai/submitLabelsOnPano"
PROD = "https://ps.example/ai/submitLabelsOnPano"


def _read_record(tmp_path):
    return json.loads((tmp_path / "results.jsonl.submission.json").read_text())


def _sidecar(tmp_path):
    return send_to_ps.load_submitted_lines(tmp_path / "results.jsonl.submitted")


# --- Submission record + resume guard ---------------------------------------------------

def test_submission_record_tracks_the_campaign(tmp_path, monkeypatch):
    """The record is the campaign's only git-committable memory of what went where: it must
    agree with the sidecar line-for-line, per endpoint, across resumed runs."""
    path = _jsonl(tmp_path, 5)
    _capture_posts(monkeypatch)

    send_to_ps.process_jsonl_file(str(path), PROD, limit=2)
    record = _read_record(tmp_path)
    assert record["total_lines"] == 5
    assert list(record["endpoints"]) == [PROD]
    state = record["endpoints"][PROD]
    assert (state["submitted_lines"], state["labels_submitted"]) == (2, 2)   # one label/record

    send_to_ps.process_jsonl_file(str(path), PROD)
    state = _read_record(tmp_path)["endpoints"][PROD]
    assert state["submitted_lines"] == 5 == len(_sidecar(tmp_path))
    assert state["labels_submitted"] == 5
    assert state["first_submission_utc"] <= state["last_submission_utc"]


def test_record_counts_come_from_the_sidecar_not_the_run(tmp_path, monkeypatch):
    """A sidecar that predates the record (a campaign started under older code) must be
    counted in full, and a run that lands nothing new must not restamp the record."""
    path = _jsonl(tmp_path, 4)
    _capture_posts(monkeypatch)
    (tmp_path / "results.jsonl.submitted").write_text("1\n2\n")

    send_to_ps.process_jsonl_file(str(path), PROD, limit=1)
    state = _read_record(tmp_path)["endpoints"][PROD]
    assert (state["submitted_lines"], state["labels_submitted"]) == (3, 3)

    send_to_ps.process_jsonl_file(str(path), PROD)
    before = (tmp_path / "results.jsonl.submission.json").read_text()
    monkeypatch.setattr(send_to_ps.socket, "gethostname", lambda: "another-host")
    send_to_ps.process_jsonl_file(str(path), PROD)          # everything already submitted
    assert (tmp_path / "results.jsonl.submission.json").read_text() == before


def test_each_sent_line_is_on_disk_before_the_next_post(tmp_path, monkeypatch):
    """Mistake: leaving sidecar lines in a buffer. A killed process (or a power cut) loses
    the buffer, and the resume then sends every one of those lines again."""
    path = _jsonl(tmp_path, 4)
    on_disk = []

    def post(payload, url, key=None):
        on_disk.append(sorted(_sidecar(tmp_path)))
        return SimpleNamespace(status_code=200, ok=True, text="")
    monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk", post)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert on_disk == [[], [1], [1, 2], [1, 2, 3]]


def test_a_resume_moves_the_last_send_time_and_keeps_the_first(tmp_path, monkeypatch):
    """Mistake: a single-type record (every live city's) whose `last_submission_utc` stays at
    the first run. "Newest campaign wins" would then place its panos where an older file did."""
    path = _jsonl(tmp_path, 2)
    _capture_posts(monkeypatch)
    for day in (1, 2):
        monkeypatch.setattr(send_to_ps, "datetime", SimpleNamespace(
            now=lambda tz=None, day=day: datetime(2026, 10, day, tzinfo=timezone.utc)))
        send_to_ps.process_jsonl_file(str(path), PROD, limit=1)
    state = _read_record(tmp_path)["endpoints"][PROD]
    assert (state["first_submission_utc"], state["last_submission_utc"]) == (
        "2026-10-01T00:00:00Z", "2026-10-02T00:00:00Z")


def test_a_sidecar_ahead_of_its_record_resumes(tmp_path, monkeypatch):
    """Mistake: refusing the one innocent mismatch, a crash after the POST and before the
    record write. The way past a refusal is the override, which drops the real guards too."""
    path = _jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=1)
    with open(tmp_path / "results.jsonl.submitted", "a") as f:
        f.write("2\n")
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert [p["pano"]["pano_id"] for p in sent] == ["PID1", "PID3", "PID4"]
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 4


def test_why_a_guard_was_overridden_outlives_the_next_run(tmp_path, monkeypatch):
    """Mistake: a resume that rewrites the record without the earlier run's overrides. The
    campaign then reads as an ordinary one to every later frame and store guard."""
    path = _jsonl(tmp_path, 2)
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=1)
    kept = {key: {"reason": key, "at_utc": "2026-09-01T00:00:00Z"} for key in (
        "mixed_decode_override", "mixed_border_override", "store_built")}
    record_path = tmp_path / "results.jsonl.submission.json"
    record_path.write_text(json.dumps({**_read_record(tmp_path), **kept}))
    send_to_ps.process_jsonl_file(str(path), PROD)
    record = _read_record(tmp_path)
    assert record["endpoints"][PROD]["submitted_lines"] == 2
    assert {key: record.get(key) for key in kept} == kept


# --- The command line --------------------------------------------------------------------

def _run_main(monkeypatch, *argv):
    """send_to_ps.main() with these arguments -> the parameters it called
    process_jsonl_file with, or None if it never did."""
    signature, calls = inspect.signature(send_to_ps.process_jsonl_file), []
    with monkeypatch.context() as m:
        m.setattr(send_to_ps, "process_jsonl_file",
                  lambda *a, **k: calls.append(signature.bind(*a, **k).arguments))
        m.setattr(sys, "argv", ["send_to_ps.py", *argv])
        send_to_ps.main()
    assert len(calls) <= 1
    return calls[0] if calls else None


@pytest.mark.parametrize("flag, changed", [
    ([], {}),
    (["--endpoint", PROD], {"endpoint_url": PROD}),
    (["--dry-run"], {"dry_run": True}),
    (["--limit", "1"], {"limit": 1}),
    (["--min-confidence", "0.4"], {"min_confidence": 0.4}),
    (["--max-confidence", "0.55"], {"max_confidence": 0.55}),
    (["--ignore-submission-guard"], {"ignore_guard": True}),
    (["--ignore-position-check"], {"ignore_position_check": True}),
    (["--reposition-live-city"], {"reposition_live_city": True}),
    (["--allow-store-file"], {"allow_store_file": True}),
    (["--allow-mixed-decode"], {"allow_mixed_decode": True}),
    (["--allow-mixed-border"], {"allow_mixed_border": True}),
    (["--no-crosswalk-gate"], {"no_crosswalk_gate": True}),
    (["--drop-ungated"], {"drop_ungated": True}),
    (["--allow-band-old-server"], {"allow_band_old_server": True}),
], ids=lambda v: v[0] if isinstance(v, list) and v else None)
def test_each_flag_turns_on_its_own_override_and_nothing_else(monkeypatch, flag, changed):
    """Mistake: main() passes 16 arguments by position, so one inserted or swapped parameter
    turns on another override; or an override whose default is on."""
    defaults = {name: p.default for name, p in
                inspect.signature(send_to_ps.process_jsonl_file).parameters.items()}
    monkeypatch.setenv("PS_INTERNAL_API_KEY", "KEY")
    got = _run_main(monkeypatch, "f.jsonl", *flag)
    assert got == {**defaults, "file_path": "f.jsonl", "api_key": "KEY", **changed}
    assert not any(v is True for v in defaults.values())


@pytest.mark.parametrize("argv", [["--limit", "0"],
                                  ["--min-confidence", "0.55", "--max-confidence", "0.55"]])
def test_an_empty_run_is_refused_on_the_command_line(monkeypatch, argv):
    with pytest.raises(SystemExit) as refused:
        _run_main(monkeypatch, "f.jsonl", *argv)
    assert refused.value.code == 2


def test_prefix_digest_prints_and_never_sends(tmp_path, monkeypatch, capsys):
    """Mistake: `--prefix-digest`, the read-only tool a refusal points to, running on into
    the send."""
    path = _jsonl(tmp_path, 3)
    first_two = b"".join(path.read_bytes().splitlines(keepends=True)[:2])
    assert _run_main(monkeypatch, str(path), "--prefix-digest", "2") is None
    out = capsys.readouterr().out
    assert hashlib.sha256(first_two).hexdigest() in out and f"total_bytes {len(first_two)}" in out
    for name, count, why in ((path, "4", "fewer than 4"), (path, "0", "must be at least 1"),
                             (tmp_path / "missing.jsonl", "1", "does not exist")):
        with pytest.raises(SystemExit) as stop:
            _run_main(monkeypatch, str(name), "--prefix-digest", count)
        assert why in f"{stop.value} {capsys.readouterr().err}"
        assert stop.value.code not in (0, None)


def test_record_written_on_interrupt(tmp_path, monkeypatch):
    """Ctrl-C mid-run: the lines that landed are in the sidecar, so the record must catch up
    with them rather than lose them until the next clean finish."""
    path = _jsonl(tmp_path, 5)
    sent = []
    ok = SimpleNamespace(status_code=200, ok=True, text="")

    def post(payload, url, key=None):
        if len(sent) == 2:
            raise KeyboardInterrupt
        sent.append(payload)
        return ok
    monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk", post)

    # The third POST may have landed, so the way out names it.
    with pytest.raises(ValueError, match=r"line 3 of .*\(pano PID3\).*may or may not be live"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert _sidecar(tmp_path) == {1, 2}
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 2


def test_an_interrupt_between_two_posts_needs_no_hand_edit(tmp_path, monkeypatch):
    """Mistake: asking a person about a line when none was in flight."""
    path = _jsonl(tmp_path, 3)
    sent = _capture_posts(monkeypatch)
    real = send_to_ps.check_source_metadata_size

    def interrupt(payload):
        if len(sent) == 2:
            raise KeyboardInterrupt
        real(payload)
    with monkeypatch.context() as m:
        m.setattr(send_to_ps, "check_source_metadata_size", interrupt)
        with pytest.raises(SystemExit) as excinfo:
            send_to_ps.process_jsonl_file(str(path), PROD)
    assert excinfo.value.code == 130
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 2
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert [p["pano"]["pano_id"] for p in sent] == ["PID1", "PID2", "PID3"]


def test_no_record_when_nothing_landed(tmp_path, monkeypatch):
    """A first run where every POST fails must not create a record claiming an endpoint
    that took nothing - editing the file afterwards would then trip the hash guard."""
    path = _jsonl(tmp_path, 2)
    monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk", lambda *a, **k: None)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert not (tmp_path / "results.jsonl.submission.json").exists()


def test_guard_refuses_a_changed_input_file(tmp_path, monkeypatch):
    """Line numbers against an edited file point at the wrong records, so a resume must stop
    rather than skip some and re-send others - unless overridden by hand."""
    path = _jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=2)

    path.write_text(path.read_text().replace("PID", "OTHER", 1))
    del sent[:]
    with pytest.raises(ValueError, match="has changed"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []

    send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=True)
    assert len(sent) == 2


def _append_records(path, pano_ids):
    with open(path, 'a', encoding='utf-8', newline='\n') as f:
        for pano_id in pano_ids:
            f.write(json.dumps(
                _record([{"x_normalized": 0.5, "y_normalized": 0.5, "confidence": 0.9}],
                        pano_id=pano_id)) + "\n")


def _append(path, count):
    """Add `count` records for panos the file does not already hold - what a gap-fill does."""
    held = sum(1 for line in path.read_text().splitlines() if line.strip())
    _append_records(path, [f"PID{held + i}" for i in range(1, count + 1)])


def test_gap_fill_append_resumes_and_reports_the_new_lines(tmp_path, monkeypatch, capsys):
    """Issue #59: `main.py --gap-fill-only` APPENDS to results.jsonl, so 'submit, gap-fill,
    submit the rest' is the expected sequence. Every recorded line keeps its number, so the
    sidecar still describes the campaign and the new lines must simply be sent."""
    path = _jsonl(tmp_path, 3)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 3
    before = _read_record(tmp_path)

    _append(path, 2)
    del sent[:]
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 2                                   # only the appended lines
    assert _sidecar(tmp_path) == {1, 2, 3, 4, 5}
    out = capsys.readouterr().out
    assert "3 line(s) are byte-for-byte unchanged and 2 new line(s) were appended" in out
    assert "none repeating a panorama_id already submitted" in out

    # ...and the record now describes the grown file, so the next run needs no override.
    record = _read_record(tmp_path)
    assert record["sha256"] != before["sha256"]
    assert record["sha256"] == send_to_ps.hash_and_count(path)[0]
    assert (record["total_lines"], record["total_bytes"]) == (5, path.stat().st_size)
    assert record["endpoints"][PROD]["submitted_lines"] == 5
    del sent[:]
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []


def test_an_append_to_a_file_over_a_megabyte_resumes(tmp_path, monkeypatch):
    """Mistake: hashing or counting the recorded prefix right only within its first 1 MiB
    chunk. Every real run is larger, so each gap-fill would be refused as an edit, and the
    way past that is the override; or an edit past the first chunk would not be seen at all,
    and the resume would send by line numbers that no longer fit."""
    path = _jsonl(tmp_path, 3)
    padded = [json.dumps({**json.loads(line), "pad": "x" * 600_000})
              for line in path.read_text().splitlines()]
    path.write_text("\n\n".join(padded) + "\n")              # blank lines are not records
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    _append_records(path, ["NEW1"])
    del sent[:]
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert [p["pano"]["pano_id"] for p in sent] == ["NEW1"]

    path.write_text(path.read_text().replace("PID3", "PIDX"))    # past the first 1 MiB
    with pytest.raises(ValueError, match="has changed"):
        send_to_ps.process_jsonl_file(str(path), PROD)


def test_a_doubled_file_refuses_even_though_the_prefix_is_intact(tmp_path, monkeypatch):
    """New bytes are not new panos. A file appended to itself (a bad copy, or a re-run after
    the gitignored already_processed.txt was lost) passes the prefix proof byte-for-byte, yet
    every appended line is a pano already live on the server."""
    path = _jsonl(tmp_path, 3)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 3

    with open(path, 'ab') as f:                             # exactly the same three records
        f.write(path.read_bytes())
    del sent[:]
    with pytest.raises(ValueError, match="3 of the 3 appended line"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []


def test_append_repeating_one_submitted_pano_refuses(tmp_path, monkeypatch):
    """One repeat is enough: it would POST that pano's labels a second time, and the server
    has no way to retire them."""
    path = _jsonl(tmp_path, 3)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)

    _append_records(path, ["PID4", "PID2", "PID5"])         # PID2 is already submitted
    del sent[:]
    with pytest.raises(ValueError, match="first: PID2"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []

    # Drop the repeated line and the same append is an ordinary resume.
    lines = path.read_text().splitlines(keepends=True)
    del lines[4]                                            # the PID2 repeat
    path.write_text("".join(lines))
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 2
    assert _sidecar(tmp_path) == {1, 2, 3, 4, 5}


def test_guard_refuses_an_edit_that_also_grew_the_file(tmp_path, monkeypatch):
    """A longer file is not automatically an append: the recorded prefix has to still hash
    the same, or the already-submitted lines were edited under their line numbers."""
    path = _jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=2)

    path.write_text(path.read_text().replace("PID", "A_LONGER_PID", 1))
    _append(path, 1)
    del sent[:]
    with pytest.raises(ValueError, match="no longer hash to the recorded digest"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []


def test_guard_refuses_a_truncated_file(tmp_path, monkeypatch):
    """Losing lines is the opposite of an append and still points the sidecar at the wrong
    records."""
    path = _jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)

    path.write_text("".join(path.read_text().splitlines(keepends=True)[:3]))
    del sent[:]
    with pytest.raises(ValueError, match="truncated"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []


def test_a_lost_sidecar_on_a_grown_file_reports_the_growth(tmp_path, monkeypatch):
    """A complete campaign plus a gap-fill is NOT 'nothing left to send': saying so either
    loses the new labels or pushes the user to an override that re-POSTs the whole file."""
    path = _jsonl(tmp_path, 5)
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)

    _append(path, 3)
    (tmp_path / "results.jsonl.submitted").unlink()
    with pytest.raises(ValueError, match="covered the whole file as recorded, but .* grown by 3"):
        send_to_ps.process_jsonl_file(str(path), PROD)


def test_a_partial_campaign_on_a_grown_file_is_not_called_complete(tmp_path, monkeypatch):
    """Same shape, but only part of the file ever went to the endpoint: the advice must not
    assert the whole file was covered when two recorded lines were never sent."""
    path = _jsonl(tmp_path, 5)
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=3)

    _append(path, 2)
    (tmp_path / "results.jsonl.submitted").unlink()
    with pytest.raises(ValueError, match="missing, truncated") as excinfo:
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert "also grown by 2 line" in str(excinfo.value)
    assert "covered the whole file" not in str(excinfo.value)


def test_append_to_a_record_with_no_byte_length_refuses_with_the_append_hint(tmp_path, monkeypatch):
    """A record written before the append check cannot prove the prefix, so it must keep
    refusing - but name the append case, since that is what the user is looking at."""
    path = _jsonl(tmp_path, 3)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)

    record_path = tmp_path / "results.jsonl.submission.json"
    legacy = json.loads(record_path.read_text())
    legacy_bytes = legacy.pop("total_bytes")
    record_path.write_text(json.dumps(legacy))
    _append(path, 2)
    del sent[:]
    with pytest.raises(ValueError, match="--prefix-digest 3"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []

    # ...and that migration works: --prefix-digest over the recorded total_lines reproduces
    # the recorded digest and hands back the total_bytes to add to the record by hand.
    assert send_to_ps.hash_through_lines(path, 3)[:2] == (legacy["sha256"], legacy_bytes)
    legacy["total_bytes"] = legacy_bytes
    record_path.write_text(json.dumps(legacy))
    send_to_ps.process_jsonl_file(str(path), PROD)           # no override needed
    assert len(sent) == 2
    assert json.loads(record_path.read_text())["total_bytes"] == path.stat().st_size


def test_prefix_digest_skips_blank_lines_like_the_submit_loop(tmp_path):
    """total_lines counts non-blank lines, so the migration helper must too - a blank line in
    the file would otherwise make an intact prefix look edited."""
    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"a":1}\n\n{"b":2}\n{"c":3}\n')
    digest, size, blank_digest, blank_size = send_to_ps.hash_through_lines(path, 2)
    assert size == len(b'{"a":1}\n\n{"b":2}\n')
    assert send_to_ps.hash_prefix(path, size)[0] == digest
    assert (blank_digest, blank_size) == (None, None)       # line 3 is not blank
    assert send_to_ps.hash_through_lines(path, 9) == (None, None, None, None)


def test_prefix_digest_offers_the_blank_tail_a_record_would_cover(tmp_path):
    """A record always describes a WHOLE file, so if that file ended with a blank line its
    sha256 covers it - and a count of non-blank lines stops short. The migration helper has
    to hand back a digest the user can actually match, so it prints that candidate too."""
    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"a":1}\n{"b":2}\n\n')
    whole_digest, whole_lines, whole_bytes = send_to_ps.hash_and_count(path)
    digest, size, blank_digest, blank_size = send_to_ps.hash_through_lines(path, whole_lines)
    assert (digest, size) != (whole_digest, whole_bytes)    # the trap the review found
    assert (blank_digest, blank_size) == (whole_digest, whole_bytes)


def test_append_naming_no_pano_refuses(tmp_path, monkeypatch):
    """A pano block with no panorama_id still POSTs (as pano_id null) but is invisible to the
    duplicate check, so an append holding one is not provably new."""
    path = _jsonl(tmp_path, 3)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)

    _append_records(path, ["PID4"])
    with open(path, 'a', encoding='utf-8', newline='\n') as f:
        nameless = _record([], pano_id="PID5")
        del nameless["pano"]["panorama_id"]
        f.write(json.dumps(nameless) + "\n")
    del sent[:]
    with pytest.raises(ValueError, match="1 of the 2 appended line\\(s\\) name no pano"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []


def test_a_record_with_a_byte_length_but_no_line_count_refuses(tmp_path):
    """The line-count check is part of the proof, so a record that cannot supply it fails
    closed rather than resuming on the prefix hash alone."""
    path = _jsonl(tmp_path, 2)
    digest, _, size = send_to_ps.hash_and_count(path)
    _append(path, 1)
    note, reason = send_to_ps.append_check({"sha256": digest, "total_bytes": size}, path, 3,
                                           path.stat().st_size)
    assert note is None and "no line count" in reason


def test_a_record_without_total_lines_is_not_interpolated_as_none(tmp_path):
    """A record with a hash but no line count has no prefix to check; the refusal must say so
    rather than print 'the first None recorded line(s)'."""
    path = _jsonl(tmp_path, 2)
    note, reason = send_to_ps.append_check({"sha256": "0" * 64}, path, 2, path.stat().st_size)
    assert note is None and "None" not in reason


def test_append_onto_a_last_line_with_no_newline_refuses(tmp_path, monkeypatch):
    """The ambiguous case that must stay fail-closed: the recorded bytes end mid-line, so
    anything added ran onto the last submitted record instead of starting a new one."""
    path = tmp_path / "results.jsonl"
    _append_records(path, ["PID1", "PID2"])
    path.write_text(path.read_text()[:-1])                   # no trailing newline
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 2

    _append(path, 1)
    del sent[:]
    with pytest.raises(ValueError, match="do not end with a newline"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []


def test_guard_refuses_when_the_sidecar_is_gone(tmp_path, monkeypatch):
    """The failure that doubles a city's labels: the sidecar is lost (or the run moves to a
    second machine) and every already-live record is POSTed again."""
    path = _jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 4

    (tmp_path / "results.jsonl.submitted").unlink()
    del sent[:]
    with pytest.raises(ValueError, match="ran to completion"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []

    # A campaign still in progress gets the lost-sidecar diagnosis instead.
    (tmp_path / "results.jsonl.submission.json").unlink()
    (tmp_path / "results.jsonl.submitted").write_text("1\n2\n")
    send_to_ps.process_jsonl_file(str(path), PROD, limit=1)   # record: 3 of 4
    (tmp_path / "results.jsonl.submitted").write_text("1\n")
    del sent[:]
    with pytest.raises(ValueError, match="missing, truncated"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []
    (tmp_path / "results.jsonl.submitted").unlink()

    # ...and the override is what lets a checked-by-hand case through.
    send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=True)
    assert len(sent) == 4


def test_guard_refuses_an_unreadable_record(tmp_path, monkeypatch):
    """A conflict-markered or truncated record must not decay into 'nothing was sent': with
    the sidecar gone too, that would re-POST the whole city with only a warning printed."""
    path = _jsonl(tmp_path, 3)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    record_path = tmp_path / "results.jsonl.submission.json"
    (tmp_path / "results.jsonl.submitted").unlink()
    del sent[:]

    # The last one parses, but an entry without `submitted_lines` read as "0 lines sent".
    for broken in ["<<<<<<< HEAD\n{}\n=======\n", record_path.read_text()[:40],
                   json.dumps({"endpoints": {PROD: {"labels_submitted": 3}}})]:
        record_path.write_text(broken)
        with pytest.raises(ValueError, match="not a readable submission record"):
            send_to_ps.process_jsonl_file(str(path), PROD)
        assert sent == []

    # The override starts a fresh record rather than crashing.
    send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=True)
    assert len(sent) == 3
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 3


def test_record_is_written_lf_with_no_temp_file_left(tmp_path, monkeypatch):
    """The record is committed, so it must be LF on every platform, and the temp file the
    atomic write goes through must not be left behind."""
    path = _jsonl(tmp_path, 2)
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert not list(tmp_path.glob("*.tmp"))
    raw = (tmp_path / "results.jsonl.submission.json").read_bytes()
    assert raw.endswith(b"}\n") and b"\r\n" not in raw


def test_test_then_prod_is_the_documented_path(tmp_path, monkeypatch):
    """The runbook's sequence: stage everything on a test instance, then submit to prod.
    The sidecar is endpoint-agnostic, so the guard must refuse to silently send prod only
    the remainder, and moving the sidecar aside must be enough - no override."""
    path = _jsonl(tmp_path, 3)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), TEST)
    assert len(sent) == 3

    del sent[:]
    with pytest.raises(ValueError, match="went to"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []

    (tmp_path / "results.jsonl.submitted").rename(tmp_path / "results.jsonl.submitted.staging")
    send_to_ps.process_jsonl_file(str(path), PROD, limit=2)
    assert len(sent) == 2
    endpoints = _read_record(tmp_path)["endpoints"]
    assert endpoints[TEST]["submitted_lines"] == 3          # test's count survives
    assert endpoints[PROD]["submitted_lines"] == 2

    # Resuming prod is an ordinary resume, and going back to test sends nothing: test is
    # complete, and a half-done prod sidecar can't be mistaken for it.
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 3
    send_to_ps.process_jsonl_file(str(path), TEST)
    assert len(sent) == 3
    (tmp_path / "results.jsonl.submitted").write_text("1\n")
    with pytest.raises(ValueError, match="ran to completion"):
        send_to_ps.process_jsonl_file(str(path), TEST)


def test_endpoint_spelling_does_not_split_a_campaign(tmp_path, monkeypatch):
    path = _jsonl(tmp_path, 2)
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=1)
    send_to_ps.process_jsonl_file(str(path), "HTTPS://PS.EXAMPLE/ai/submitLabelsOnPano/")
    endpoints = _read_record(tmp_path)["endpoints"]
    assert list(endpoints) == [PROD] and endpoints[PROD]["submitted_lines"] == 2


def test_hash_and_count_handles_a_missing_trailing_newline(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"a":1}\n{"b":2}')
    digest, lines, size = send_to_ps.hash_and_count(path)
    assert lines == 2 and len(digest) == 64 and size == 15
    path.write_bytes(b'{"a":1}\n{"b":2}\n')
    assert send_to_ps.hash_and_count(path)[1] == 2


def test_dry_run_writes_no_submission_record(tmp_path):
    """A dry run POSTs nothing, so it must leave no trace and stay usable on a stale file."""
    path = _jsonl(tmp_path, 2)
    send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True)
    assert not (tmp_path / "results.jsonl.submission.json").exists()


def test_guard_refuses_a_record_in_the_old_flat_shape(tmp_path, monkeypatch):
    """A record from before the per-endpoint format is a real record of a real campaign, so
    it must be migrated by hand, not read as 'nothing sent'."""
    path = _jsonl(tmp_path, 2)
    sent = _capture_posts(monkeypatch)
    (tmp_path / "results.jsonl.submission.json").write_text(json.dumps({
        "input_file": "results.jsonl", "sha256": "0" * 64, "total_lines": 2,
        "submitted_lines": 2, "labels_submitted": 2, "endpoints": [PROD]}))
    with pytest.raises(ValueError, match="not a readable submission record"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []


def test_failed_and_malformed_lines_stay_out_of_the_sidecar(tmp_path, monkeypatch):
    """Only lines that got a 200 are recorded, so a failed POST or a corrupt line is retried
    next run rather than silently counted as submitted; blank lines are ignored."""
    path = tmp_path / "results.jsonl"
    _append_records(path, ["PID1", "PID2", "PID3"])
    first, rest = path.read_text().split("\n", 1)
    path.write_text(f"{first}\n\nnot json\n{rest}")
    ok = SimpleNamespace(status_code=200, ok=True, text="")
    calls = []
    monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk",
                        lambda p, u, k=None: calls.append(p) or (ok if len(calls) != 2 else None))

    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(calls) == 3                                  # the 3 parseable records
    assert _sidecar(tmp_path) == {1, 5}                     # line 4's POST failed
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 2

    send_to_ps.process_jsonl_file(str(path), PROD)          # the failed one is retried
    assert len(calls) == 4 and _sidecar(tmp_path) == {1, 4, 5}


def test_missing_input_file_is_reported_not_raised(tmp_path, capsys):
    send_to_ps.process_jsonl_file(str(tmp_path / "nope.jsonl"), PROD)
    assert "does not exist" in capsys.readouterr().out


# --- HTTP client: what gets retried ------------------------------------------------------

def _fake_post(monkeypatch, outcomes):
    """requests.post stand-in that yields each outcome in turn: an int status code, or an
    exception instance to raise. Backoff sleeps are recorded, not slept."""
    calls, sleeps = [], []
    outcomes = list(outcomes)

    def post(url, json=None, headers=None, timeout=None):
        calls.append(headers)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(status_code=outcome, json=lambda: {"status": outcome}, text="")
    monkeypatch.setattr(send_to_ps.requests, "post", post)
    monkeypatch.setattr(send_to_ps.time, "sleep", sleeps.append)
    return calls, sleeps


def test_post_sends_the_key_as_a_bearer_token(monkeypatch):
    calls, _ = _fake_post(monkeypatch, [200])
    assert send_to_ps.send_to_project_sidewalk({}, PROD, api_key="SECRET").status_code == 200
    assert calls[0]["Authorization"] == "Bearer SECRET"
    calls, _ = _fake_post(monkeypatch, [200])
    send_to_ps.send_to_project_sidewalk({}, PROD)
    assert "Authorization" not in calls[0]


def test_post_does_not_retry_a_4xx(monkeypatch):
    """401/400 mean the key or payload is wrong; hammering the server won't change that."""
    calls, sleeps = _fake_post(monkeypatch, [401, 200])
    assert send_to_ps.send_to_project_sidewalk({}, PROD) is None
    assert len(calls) == 1 and sleeps == []


def test_post_retries_5xx_and_connection_errors_with_backoff(monkeypatch):
    calls, sleeps = _fake_post(monkeypatch, [503, send_to_ps.requests.exceptions.ConnectionError("down"), 200])
    assert send_to_ps.send_to_project_sidewalk({}, PROD).status_code == 200
    assert len(calls) == 3 and sleeps == send_to_ps.RETRY_BACKOFF_SECONDS


def test_post_gives_up_after_max_attempts(monkeypatch):
    calls, sleeps = _fake_post(monkeypatch, [500] * send_to_ps.MAX_ATTEMPTS + [200])
    with pytest.raises(send_to_ps.OutcomeUnknown):        # a 500 that is not PS's own words
        send_to_ps.send_to_project_sidewalk({}, PROD)
    assert len(calls) == send_to_ps.MAX_ATTEMPTS
    assert len(sleeps) == send_to_ps.MAX_ATTEMPTS - 1     # no sleep after the last attempt


def test_guard_refuses_a_sidecar_that_outgrew_this_endpoint(tmp_path, monkeypatch):
    """The gap a plain 'endpoint unknown' check leaves: prod took a pilot, the full run went
    to test on a fresh sidecar, and 'prod for the rest' would then skip everything. The
    sidecar holding MORE than prod's recorded count while test has a count is the tell."""
    path = _jsonl(tmp_path, 5)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=2)                 # prod pilot
    (tmp_path / "results.jsonl.submitted").rename(tmp_path / "results.jsonl.submitted.prod")
    send_to_ps.process_jsonl_file(str(path), TEST)                          # full test run
    assert len(sent) == 7

    del sent[:]
    with pytest.raises(ValueError, match="says only 2 went to"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []

    # The override sends only the remainder (nothing here) and takes the lines as prod's, as the
    # message says. Here that is wrong, and the printed hint says how to undo it (next test).
    send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=True)
    record = _read_record(tmp_path)
    assert sent == [] and record["endpoints"][PROD]["credited_by_hand"]["submitted_lines"] == (
        "from 2 to 5")
    record["endpoints"][PROD]["submitted_lines"] = 2
    (tmp_path / "results.jsonl.submission.json").write_text(json.dumps(record))

    # Prod's own sidecar holds only what went to prod, as the hint asks: an ordinary resume.
    (tmp_path / "results.jsonl.submitted.prod").replace(tmp_path / "results.jsonl.submitted")
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 3
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 5


@pytest.mark.parametrize("kind", ["single", "types", "band"])
@pytest.mark.parametrize("on_test", [2, None])
@pytest.mark.parametrize("pilot", [0, 1])
def test_the_undo_hint_leaves_every_pano_live_once(tmp_path, monkeypatch, capsys, kind, on_test,
                                                   pilot):
    """Mistake: a hint for a wrong --ignore-submission-guard that is right only when that run
    sent nothing. Here the sidecar is the test server's (2 lines, or all), prod really holds
    `pilot` lines, the override says otherwise, and a person does what is printed."""
    go = {}
    if kind == "types":
        from test_multitype_submit import XWALK, _two_type_line
        from detectors import registry
        monkeypatch.setitem(registry.SPECS, XWALK, registry.DetectorSpec(
            XWALK, "detectors.xwalk", "XwalkDetector", 0.1, 0.5, 0.6, False))
        path = tmp_path / "results.jsonl"
        path.write_text("".join(json.dumps(_two_type_line(n, [
            ("CurbRamp", 0.5, 0.25, 0.9), (XWALK, 0.25, 0.6, 0.95)])) + "\n"
            for n in range(1, 5)))
    else:
        path = _banded_jsonl(tmp_path, 4) if kind == "band" else _jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    if kind == "band":
        go = dict(BAND, allow_band_old_server=True)
        for url in (TEST, PROD):
            send_to_ps.process_jsonl_file(str(path), url, min_confidence=0.55)
            (tmp_path / "results.jsonl.submitted").unlink()

    def sidecars():
        return list(tmp_path.glob("*.submitted"))

    def live(url):
        return sorted((p["pano"]["pano_id"], p.get("label_type")) for u, p in on if u == url)
    on = []

    def send(url, **kw):
        del sent[:]
        capsys.readouterr()
        send_to_ps.process_jsonl_file(str(path), url, **go, **kw)
        on.extend((url, p) for p in sent)
        return capsys.readouterr().out
    if pilot:
        send(PROD, limit=pilot)
        for p in sidecars():
            p.unlink()
    send(TEST, limit=on_test)
    truth = {p.name: set(range(1, pilot + 1)) for p in sidecars()}      # what prod holds
    with pytest.raises(ValueError, match="has a count too"):
        send(PROD)
    held = {p.name: len(_sidecar_numbers(p)) for p in sidecars()}
    out = send(PROD, ignore_guard=True)

    hints = re.findall(r"In (\S+) keep only the line numbers that did go to (\S+?) \(the last (\d+) "
                       r"are this run's own: keep those\)\. In (\S+) set that server's (\S+) to how "
                       r"many you kept(?:, its min_confidence to (\S+) and its labels_submitted to (\d+))?\. ",
                       out)
    assert len(hints) == (2 if kind == "types" else 1) and "Do not move the sidecar aside" in out
    for name, url, own, record_name, field, confidence, labels in hints:
        numbers = _sidecar_numbers(tmp_path / name)
        assert (url, int(own)) == (PROD, len(numbers) - held[name])
        kept = [n for i, n in enumerate(numbers) if n in truth[name] or i >= held[name]]
        (tmp_path / name).write_text("".join(f"{n}\n" for n in kept))
        record = _read_record(tmp_path)
        entry = record["endpoints"][url]
        if confidence:
            entry.update(min_confidence=float(confidence), labels_submitted=int(labels))
        *keys, last = re.split(r"(?<!\d)\.|\.(?!\d)", field)
        for key in keys:
            entry = entry[key]
        entry[last] = len(kept)
        (tmp_path / record_name).write_text(json.dumps(record))
    send(PROD)

    twin = tmp_path / "twin"                    # the same file, sent to prod with no mishap
    twin.mkdir()
    (twin / "results.jsonl").write_bytes(path.read_bytes())
    done = live(PROD)
    path, on, record = twin / "results.jsonl", [], _read_record(tmp_path)["endpoints"][PROD]
    if kind == "band":
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    send(PROD)
    assert done == live(PROD) and len(set(done)) == len(done) > 1
    plain = _read_record(twin)["endpoints"][PROD]
    for key in ("submitted_lines", "labels_submitted", "min_confidence"):
        assert record[key] == plain[key]


def _sidecar_numbers(path):
    return [int(n) for n in path.read_text().split()]


def test_guard_refuses_a_changed_min_confidence(tmp_path, monkeypatch):
    """One server, one threshold: the record counts labels at a single --min-confidence,
    and a campaign that switched mid-way would certify a number the server never got."""
    path = _jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=2, min_confidence=0.55)
    del sent[:]
    with pytest.raises(ValueError, match="--min-confidence 0.55"):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3)
    assert sent == []
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    assert len(sent) == 2


def test_dry_run_is_exempt_from_the_record_guard(tmp_path, capsys):
    """Step 1 of the runbook must always be safe: a dry run beside a broken record, or on
    a file that has changed since submission, still previews and touches nothing."""
    path = _jsonl(tmp_path, 2)
    record_path = tmp_path / "results.jsonl.submission.json"
    record_path.write_text("<<<<<<< HEAD\n")
    send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True)
    assert "Successfully processed:        2" in capsys.readouterr().out
    assert record_path.read_text() == "<<<<<<< HEAD\n"


def test_hash_and_count_counts_only_non_blank_lines(tmp_path):
    """total_lines is what a complete sidecar reaches, so blank lines - which the submit
    loop skips - must not count, or a finished campaign reads as an unfinished one."""
    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"a":1}\r\n\r\n{"b":2}\n\n')
    assert send_to_ps.hash_and_count(path)[1] == 2


# --- Position gate (SidewalkWebpage#5361) -----------------------------------------------

def _mapillary_jsonl(tmp_path, count, name="results.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps({**_record([]), "pano": {
        **_record([], pano_id=f"PID{i}")["pano"], "source": "mapillary", "sequence_id": "A"}})
        + "\n" for i in range(1, count + 1)))
    return path


def _write_check(path, flagged=(), digest=None, **overrides):
    import position_check
    check = {"checked_at": "2026-09-16T00:00:00Z", "flagged_sequences": list(flagged),
             "results_sha256": digest or position_check.file_sha256(path), "rule": position_check.RULE,
             **{k: v for k, _, v in position_check.RULE_PARAMETERS}, **overrides}
    position_check.check_path_for(path).write_text(json.dumps(check), encoding="utf-8")


def test_position_gate_treats_another_rule_or_moved_knobs_as_stale(tmp_path, monkeypatch):
    """A zero-flag check proves nothing unless it was written under the rule the gate
    applies, with the knobs at their constants: `--threshold 100` or a huge --min-sequence
    would otherwise wave a drifted file through under the right RULE name."""
    path = _mapillary_jsonl(tmp_path, 2)
    sent = _capture_posts(monkeypatch)
    for overrides, why in (({"rule": None}, "pre-#62 signed-bias rule"),
                           ({"rule": "paired-unsigned-v0"}, "paired-unsigned-v0"),
                           ({"threshold_m": 100.0}, r"threshold_m = 100, not GROSS_OFF_STREET_M = 5"),
                           ({"min_sequence": 500}, "min_sequence = 500"),
                           ({"resolution_floor_m": 0.5}, "resolution_floor_m = 0.5"),
                           ({"max_iqr_ratio": 99}, "max_iqr_ratio = 99")):
        _write_check(path, **overrides)
        with pytest.raises(ValueError, match=f"is stale.*{why}.*--ignore-position-check"):
            send_to_ps.process_jsonl_file(str(path), PROD)
    check = json.loads(send_to_ps.position_check.check_path_for(path).read_text())
    del check["max_iqr_ratio"]                         # a knob not recorded at all
    send_to_ps.position_check.check_path_for(path).write_text(json.dumps(check))
    with pytest.raises(ValueError, match="max_iqr_ratio not recorded"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []
    _write_check(path)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 2


def test_position_gate_refuses_unchecked_stale_and_flagged_mapillary_files(tmp_path, monkeypatch):
    """The only way to submit a Mapillary file whose pano positions were not checked, were
    checked before it changed, or are flagged is to type --ignore-position-check."""
    path = _mapillary_jsonl(tmp_path, 3)
    sent = _capture_posts(monkeypatch)

    with pytest.raises(ValueError, match="no position check"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    _write_check(path, flagged=["A"])
    with pytest.raises(ValueError, match="reposition.py"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    _write_check(path, digest="0" * 64)
    with pytest.raises(ValueError, match="different version"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert sent == []

    # Dry runs are exempt (they POST nothing); the override warns and sends.
    send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True)
    assert sent == []
    send_to_ps.process_jsonl_file(str(path), PROD, ignore_position_check=True)
    assert len(sent) == 3
    # ...and the record says the gate was bypassed, and why.
    state = json.loads(send_to_ps.submission_record_path(str(path)).read_text())["endpoints"][
        send_to_ps.canonical_endpoint(PROD)]
    assert state["position_check"]["overridden"] and "different version" in state["position_check"]["reason"]


def test_position_gate_passes_a_clean_matching_check_and_records_it(tmp_path, monkeypatch):
    path = _mapillary_jsonl(tmp_path, 2)
    sent = _capture_posts(monkeypatch)
    _write_check(path)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 2
    record = json.loads(send_to_ps.submission_record_path(str(path)).read_text())
    state = record["endpoints"][send_to_ps.canonical_endpoint(PROD)]
    assert state["position_check"]["flagged"] == 0
    assert state["position_check"]["results_sha256"] == record["sha256"]

    # A reposition.py output is gated on the check written beside IT.
    out = _mapillary_jsonl(tmp_path, 2, name="results.check.jsonl")
    with pytest.raises(ValueError, match="results.check.position_check.json missing"):
        send_to_ps.process_jsonl_file(str(out), PROD)
    _write_check(out)
    send_to_ps.process_jsonl_file(str(out), PROD)
    assert len(sent) == 4


def test_position_gate_ignores_non_mapillary_files(tmp_path, monkeypatch):
    """GSV/Panoramax carry one position; there is nothing to switch, so nothing to gate."""
    path = _jsonl(tmp_path, 2)   # the GSV fixture, no check beside it
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 2


# --- Band campaigns (issue #20: a live city gets the labels a lower threshold adds) --------

def _banded_jsonl(tmp_path, count):
    """Every record has one 0.9 label; odd records also carry one in [0.3, 0.55)."""
    path = tmp_path / "results.jsonl"
    lines = []
    for i in range(1, count + 1):
        dets = [{"x_normalized": 0.5, "y_normalized": 0.5, "confidence": 0.9}]
        if i % 2:
            dets.append({"x_normalized": 0.2, "y_normalized": 0.6, "confidence": 0.4})
        dets.append({"x_normalized": 0.1, "y_normalized": 0.1, "confidence": 0.2})  # sub-band
        lines.append(json.dumps(_record(dets, pano_id=f"PID{i}")) + "\n")
    path.write_text("".join(lines))
    return path


def test_transform_record_band_is_half_open():
    payload = send_to_ps.transform_record(_record([
        {"x_normalized": 0.5, "y_normalized": 0.5, "confidence": 0.55},   # excluded: == max
        {"x_normalized": 0.5, "y_normalized": 0.5, "confidence": 0.549},
        {"x_normalized": 0.5, "y_normalized": 0.5, "confidence": 0.3},    # included: == min
        {"x_normalized": 0.5, "y_normalized": 0.5, "confidence": 0.29},
    ]), min_confidence=0.3, max_confidence=0.55)
    assert [l["confidence"] for l in payload["labels"]] == [0.549, 0.3]


def test_band_ships_only_the_new_labels_and_skips_empty_records(tmp_path, monkeypatch):
    """After a complete 0.55 campaign, the 0.3-0.55 band POSTs exactly the band labels,
    for exactly the records that have one, from its own sidecar, and the record says so."""
    path = _banded_jsonl(tmp_path, 6)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    assert len(sent) == 6
    del sent[:]

    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    assert [p["pano"]["pano_id"] for p in sent] == ["PID1", "PID3", "PID5"]
    assert all([l["confidence"] for l in p["labels"]] == [0.4] for p in sent)
    # The band's sidecar marks every line handled, POSTed or not; the base one is untouched.
    band_sidecar = tmp_path / "results.jsonl.band-0.3-0.55.submitted"
    assert send_to_ps.load_submitted_lines(band_sidecar) == set(range(1, 7))
    assert _sidecar(tmp_path) == set(range(1, 7))

    state = _read_record(tmp_path)["endpoints"][PROD]
    assert state["bands"]["0.3-0.55"]["submitted_lines"] == 6
    assert state["bands"]["0.3-0.55"]["labels_submitted"] == 3
    assert state["min_confidence"] == 0.3            # the server now holds down to 0.3
    assert state["labels_submitted"] == 6 + 3
    assert state["submitted_lines"] == 6             # the base campaign's count is kept

    # Re-running the band sends nothing more.
    del sent[:]
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    assert sent == []


def test_band_resumes_from_its_own_sidecar(tmp_path, monkeypatch):
    path = _banded_jsonl(tmp_path, 6)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    del sent[:]
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True,
                                  limit=3)                      # lines 1-3: PID1, PID3 POSTed
    assert [p["pano"]["pano_id"] for p in sent] == ["PID1", "PID3"]
    state = _read_record(tmp_path)["endpoints"][PROD]
    assert state["bands"]["0.3-0.55"]["submitted_lines"] == 3
    assert state["min_confidence"] == 0.55           # not complete yet: server still at 0.55
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    assert [p["pano"]["pano_id"] for p in sent] == ["PID1", "PID3", "PID5"]
    assert _read_record(tmp_path)["endpoints"][PROD]["min_confidence"] == 0.3


@pytest.mark.parametrize("setup, message", [
    ("none", "records no campaign"),
    ("incomplete", "COMPLETE campaign"),
    ("wrong_max", "--max-confidence 0.55, not 0.5"),
    ("changed_file", "is not the file"),
])
def test_band_refusals(tmp_path, monkeypatch, setup, message):
    """A band is allowed only on top of a complete campaign at exactly --max-confidence,
    on the unchanged file; anything else would double labels or leave a gap."""
    path = _banded_jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    max_conf = 0.55
    if setup == "incomplete":
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55, limit=2)
    elif setup in ("wrong_max", "changed_file"):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
        if setup == "wrong_max":
            max_conf = 0.5
        else:
            with open(path, "a") as f:
                f.write(json.dumps(_record([], pano_id="PID9")) + "\n")
    del sent[:]
    with pytest.raises(ValueError, match=message):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3,
                                      max_confidence=max_conf,
                                      allow_band_old_server=True)
    assert sent == []


def test_band_sidecar_from_another_endpoint_is_refused(tmp_path, monkeypatch):
    """Test then prod: the band sidecar is endpoint-agnostic like the base one, so the
    prod band must start from its own sidecar, not skip the lines test took."""
    path = _banded_jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    for url in (TEST, PROD):
        send_to_ps.process_jsonl_file(str(path), url, min_confidence=0.55)
        (tmp_path / "results.jsonl.submitted").unlink()
    send_to_ps.process_jsonl_file(str(path), TEST, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    del sent[:]
    with pytest.raises(ValueError, match="only 0 of the 0.3-0.55 band went to .*move the sidecar aside"):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                      allow_band_old_server=True)
    assert sent == []
    (tmp_path / "results.jsonl.band-0.3-0.55.submitted").unlink()
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    assert [p["pano"]["pano_id"] for p in sent] == ["PID1", "PID3"]
    record = _read_record(tmp_path)
    assert record["endpoints"][TEST]["min_confidence"] == 0.3
    assert record["endpoints"][PROD]["min_confidence"] == 0.3


def test_base_resume_after_a_band_never_suggests_an_upward_band(tmp_path, monkeypatch):
    """Once a server holds 0.3, a plain run at 0.55 is refused WITHOUT a band hint — a band
    is [min, max) and only ever adds a lower tier, so there is no route upward. A plain run
    at 0.3 with the base sidecar gone is still caught as a lost sidecar."""
    path = _banded_jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    del sent[:]
    with pytest.raises(ValueError, match="already holds every label") as excinfo:
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    # The bug this guards: the hint used to be built unconditionally, so it printed the
    # impossible "--min-confidence 0.55 --max-confidence 0.3" (min must be below max).
    assert "--max-confidence 0.3" not in str(excinfo.value)
    (tmp_path / "results.jsonl.submitted").unlink()
    with pytest.raises(ValueError, match="accounts for only 0"):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3)
    assert sent == []


def test_base_resume_below_the_recorded_tier_still_names_the_band(tmp_path, monkeypatch):
    """The downward case keeps the hint: a server holding 0.55 told to run at 0.3 is sent
    to the band route, which is the one thing that adds a tier without re-sending."""
    path = _banded_jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    del sent[:]
    with pytest.raises(ValueError,
                       match=r"--min-confidence 0\.3 --max-confidence 0\.55"):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3)
    assert sent == []


def test_band_dry_run_prints_only_band_payloads_and_records_nothing(tmp_path, monkeypatch, capsys):
    path = _banded_jsonl(tmp_path, 4)
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    before = (tmp_path / "results.jsonl.submission.json").read_text()
    send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True, min_confidence=0.3,
                                  max_confidence=0.55,
                                  allow_band_old_server=True)
    out = capsys.readouterr().out
    assert out.count('"pano_id"') == 2
    assert not (tmp_path / "results.jsonl.band-0.3-0.55.submitted").exists()
    assert (tmp_path / "results.jsonl.submission.json").read_text() == before


# --- Band campaigns: the ways a second campaign could duplicate live labels ---------------

def _append_banded(path, pano_ids):
    """Append panos that carry a band label, i.e. what a gap-fill adds to a banded file."""
    with open(path, 'a', encoding='utf-8', newline='\n') as f:
        for pano_id in pano_ids:
            f.write(json.dumps(_record([
                {"x_normalized": 0.5, "y_normalized": 0.5, "confidence": 0.9},
                {"x_normalized": 0.2, "y_normalized": 0.6, "confidence": 0.4},
            ], pano_id=pano_id)) + "\n")


def test_band_re_run_after_a_gap_fill_refuses_instead_of_resending(tmp_path, monkeypatch):
    """The completed-band exemption must be judged against the file as it is NOW.

    Sequence that used to duplicate: band completes -> gap-fill (#32) appends panos -> the
    base campaign ships them at the band's floor via the append path -> the band command is
    re-run by accident. The band sidecar never saw the appended line numbers, so their
    [0.3, 0.55) labels were POSTed a second time, and PS is insert-only.
    """
    path = _banded_jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    assert _read_record(tmp_path)["endpoints"][PROD]["min_confidence"] == 0.3

    _append_banded(path, ["PID5", "PID6"])
    del sent[:]
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3)   # the append path
    assert {p["pano"]["pano_id"] for p in sent} == {"PID5", "PID6"}

    del sent[:]
    with pytest.raises(ValueError, match="belong to the BASE campaign"):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                      allow_band_old_server=True)
    assert sent == []


def test_band_over_a_file_with_nothing_in_the_band_is_refused(tmp_path, monkeypatch):
    """A legacy file holds nothing below 0.55, so a band over it POSTs nothing, marks every
    line done, and then records the endpoint as holding 0.3 - a record that lies about a
    live server. That is the first command anyone would try on a pre-storage-floor city."""
    path = _jsonl(tmp_path, 4)          # every record has one 0.9 label and nothing else
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    del sent[:]
    with pytest.raises(ValueError, match="holds no labels at all in"):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                      allow_band_old_server=True)
    assert sent == []
    # The record must be exactly as the base campaign left it.
    assert _read_record(tmp_path)["endpoints"][PROD]["min_confidence"] == 0.55
    assert "bands" not in _read_record(tmp_path)["endpoints"][PROD]


def test_band_refusal_names_the_storage_floor_when_the_run_records_one(tmp_path, monkeypatch):
    path = _jsonl(tmp_path, 2)
    (tmp_path / "manifest.json").write_text(json.dumps({"detection_storage_floor": 0.55}))
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    with pytest.raises(ValueError, match="detection_storage_floor is 0.55"):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                      allow_band_old_server=True)


def test_lost_band_sidecar_on_a_complete_band_is_a_noop(tmp_path, monkeypatch, capsys):
    """Nothing is left to send, so refusing would only push the user to the override - which
    with an empty sidecar would re-POST the entire band."""
    path = _banded_jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    before = (tmp_path / "results.jsonl.submission.json").read_text()
    (tmp_path / "results.jsonl.band-0.3-0.55.submitted").unlink()

    del sent[:]
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    assert sent == []
    assert "Nothing to do" in capsys.readouterr().out
    assert (tmp_path / "results.jsonl.submission.json").read_text() == before


def test_a_half_sent_band_is_on_disk_and_refuses_without_its_sidecar(tmp_path, monkeypatch):
    """Mistake: a band's progress kept in a buffer, or a band whose sidecar is lost starting
    again from line 1: its labels are live, so each would be sent a second time."""
    path = _banded_jsonl(tmp_path, 4)
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    sidecar, on_disk = tmp_path / "results.jsonl.band-0.3-0.55.submitted", []

    def post(payload, url, key=None):
        on_disk.append(len(send_to_ps.load_submitted_lines(sidecar)))
        return SimpleNamespace(status_code=200, ok=True, text="")
    monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk", post)
    band = dict(min_confidence=0.3, max_confidence=0.55, allow_band_old_server=True)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=3, **band)
    assert on_disk == [0, 2]             # line 2 holds nothing in the band: marked, not sent
    sidecar.unlink()
    with pytest.raises(ValueError, match="missing or truncated.*Restore it first"):
        send_to_ps.process_jsonl_file(str(path), PROD, **band)
    assert len(on_disk) == 2


def test_lost_band_sidecar_noop_is_not_downgraded_by_the_override(tmp_path, monkeypatch):
    """--ignore-submission-guard turns refusals into warnings and carries on. Here that
    would re-POST the whole band, so the completion stop must not be a refusal at all."""
    path = _banded_jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    (tmp_path / "results.jsonl.band-0.3-0.55.submitted").unlink()
    del sent[:]
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True,
                                  ignore_guard=True)
    assert sent == []


def test_a_second_band_chains_below_the_first(tmp_path, monkeypatch):
    """Once 0.3-0.55 has landed the endpoint holds 0.3, so the next tier down is
    --max-confidence 0.3. Every record in the fixture carries a 0.2 label."""
    path = _banded_jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    del sent[:]
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.2, max_confidence=0.3,
                                  allow_band_old_server=True)
    assert len(sent) == 4 and all(len(p["labels"]) == 1 for p in sent)
    state = _read_record(tmp_path)["endpoints"][PROD]
    assert state["min_confidence"] == 0.2
    assert set(state["bands"]) == {"0.3-0.55", "0.2-0.3"}
    # 4 base (0.9) + 2 first band (odd records only) + 4 second band (0.2 on every record).
    assert state["labels_submitted"] == 10


def test_band_completion_adds_its_labels_exactly_once(tmp_path, monkeypatch):
    """`was_complete` is what stops a re-run from adding the band's labels to the endpoint
    total a second time."""
    path = _banded_jsonl(tmp_path, 4)
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    total = _read_record(tmp_path)["endpoints"][PROD]["labels_submitted"]
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True)
    assert _read_record(tmp_path)["endpoints"][PROD]["labels_submitted"] == total


def test_a_band_forced_onto_a_file_with_no_record_still_writes_a_readable_one(tmp_path,
                                                                             monkeypatch):
    """Reachable only via the override, but the record it leaves must not be one the next
    run refuses as unreadable - that would strand the campaign with no way back."""
    path = _banded_jsonl(tmp_path, 4)
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                  allow_band_old_server=True,
                                  ignore_guard=True)
    record_path = tmp_path / "results.jsonl.submission.json"
    send_to_ps.load_submission_record(record_path)          # must not raise
    state = json.loads(record_path.read_text())["endpoints"][PROD]
    assert state["submitted_lines"] == 0                    # honest: no base campaign ran
    assert state["bands"]["0.3-0.55"]["submitted_lines"] == 4


def test_a_band_on_a_record_with_no_threshold_says_so(tmp_path, monkeypatch):
    """A record from before min_confidence was tracked cannot say what tier the server
    holds, so it must be repaired by hand rather than guessed at."""
    path = _banded_jsonl(tmp_path, 4)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    record_path = tmp_path / "results.jsonl.submission.json"
    record = json.loads(record_path.read_text())
    del record["endpoints"][PROD]["min_confidence"]
    record_path.write_text(json.dumps(record))
    del sent[:]
    with pytest.raises(ValueError, match="predates threshold tracking"):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                      allow_band_old_server=True)
    assert sent == []


# --- The nadir / camera-rig mask ----------------------------------------------------------

def _at_dip(deg, conf=0.4):
    """A detection `deg` degrees below the horizon: y_normalized 0.5 is the horizon."""
    return {"x_normalized": 0.5, "y_normalized": 0.5 + deg / 180.0, "confidence": conf}


def test_rig_mask_threshold_sits_between_the_measured_true_and_false_populations():
    """Laurens validations, 2026-09-22: the shallowest label a validator marked correct is
    46.1 deg below the horizon; the shallowest rig false positive is 51.7 deg. The constant
    must separate them, or it is either dropping real ramps or keeping vehicle roofs."""
    assert 46.1 < detectors.NADIR_MASK_DEG < 51.7
    assert not detectors.on_camera_rig(0.5 + 46.1 / 180.0)   # a real ramp, 2.5 m out
    assert detectors.on_camera_rig(0.5 + 51.7 / 180.0)       # the rig, 2.1 m out
    assert not detectors.on_camera_rig(0.5)                  # the horizon
    assert detectors.on_camera_rig(1.0)                      # straight down


def test_transform_record_drops_detections_on_the_camera_rig():
    payload = send_to_ps.transform_record(_record([
        _at_dip(10), _at_dip(40), _at_dip(46), _at_dip(52), _at_dip(60),
    ]), min_confidence=0.30)
    dips = [round((lbl["pano_y"] / 8192 - 0.5) * 180) for lbl in payload["labels"]]
    assert dips == [10, 40, 46]


def test_the_rig_mask_can_be_turned_off_to_reconstruct_an_older_campaign():
    """What is already live is already live: a record derived from a campaign that shipped
    before the mask existed has to count what that campaign actually sent."""
    rec = _record([_at_dip(10), _at_dip(60)])
    assert len(send_to_ps.transform_record(rec, 0.30)["labels"]) == 1
    assert len(send_to_ps.transform_record(rec, 0.30, mask_rig=False)["labels"]) == 2


def test_rig_detections_are_never_posted(tmp_path, monkeypatch):
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [
        _record([_at_dip(20, 0.9)], "A"),                  # a real ramp
        _record([_at_dip(60, 0.9)], "B"),                  # a roof rack, above threshold
        _record([_at_dip(20, 0.9), _at_dip(60, 0.9)], "C"),
    ]), encoding="utf-8", newline="\n")
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    # B has nothing left once the rig detection is dropped, but it is still submitted as a
    # "checked, nothing found" pano — exactly like a record whose peaks are all sub-threshold.
    assert [(p["pano"]["pano_id"], len(p["labels"])) for p in sent] == [("A", 1), ("B", 0), ("C", 1)]


def test_count_band_labels_in_file_honours_the_mask_both_ways(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [
        _record([_at_dip(20, 0.4), _at_dip(60, 0.4)], "A"),
        _record([_at_dip(60, 0.4)], "B"),
    ]), encoding="utf-8", newline="\n")
    assert send_to_ps.count_band_labels_in_file(path, 0.30, 0.55) == 1
    assert send_to_ps.count_band_labels_in_file(path, 0.30, 0.55, mask_rig=False) == 3


def test_a_campaign_from_before_the_mask_is_recounted_with_its_rig_labels(tmp_path, monkeypatch):
    """Mistake: reading a record without `rig_masked` as masked. That campaign's rig labels
    are live, so the record would say the server holds fewer labels than it does."""
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps(_record([_at_dip(20, 0.9), _at_dip(60, 0.8)], "PID1")) + "\n")
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    record = _read_record(tmp_path)
    assert record["endpoints"][PROD].pop("rig_masked") is True
    (tmp_path / "results.jsonl.submission.json").write_text(json.dumps(record))
    with open(path, "a") as f:
        f.write(json.dumps(_record([_at_dip(20, 0.9)], "PID2")) + "\n")
    send_to_ps.process_jsonl_file(str(path), PROD)
    state = _read_record(tmp_path)["endpoints"][PROD]
    assert (state["rig_masked"], state["labels_submitted"]) == (False, 3)


def test_a_band_that_is_all_rig_detections_is_refused(tmp_path, monkeypatch):
    """The zero-band-labels guard counts what would actually SHIP, so a file whose entire
    band is vehicle roof is caught by it rather than completing silently."""
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [
        _record([_at_dip(20, 0.9), _at_dip(60, 0.4)], "A"),
        _record([_at_dip(20, 0.9), _at_dip(60, 0.4)], "B"),
    ]), encoding="utf-8", newline="\n")
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    del sent[:]
    with pytest.raises(ValueError, match="holds no labels at all in"):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.3, max_confidence=0.55,
                                      allow_band_old_server=True)
    assert sent == []


def test_oversized_source_metadata_is_refused_before_the_post(tmp_path, monkeypatch, capsys):
    """PS answers a >64 KB source_metadata with a 400 for the whole record, which this
    script treats as permanent. Refuse it here instead, loudly, and leave it unsent (not
    in the sidecar) while the records around it go through."""
    records = [_record([], pano_id=f"PID{i}") for i in (1, 2, 3)]
    for rec in records:
        rec["pano"]["source"] = "panoramax"    # a provider blob, sent as-is
    records[1]["pano"]["source_metadata"] = {"blob": "x" * (64 * 1024)}
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    sent = _capture_posts(monkeypatch)

    send_to_ps.process_jsonl_file(str(path), "https://ps.example/ai")
    assert [p["pano"]["pano_id"] for p in sent] == ["PID1", "PID3"]
    assert send_to_ps.load_submitted_lines(tmp_path / "results.jsonl.submitted") == {1, 3}
    out = capsys.readouterr().out
    assert "Line 2: REFUSED" in out and "65,536-byte cap" in out


# --- Live-city guard (issue #62: repositioning a shipped city duplicates its live labels) --

def _positioned(tmp_path, name, lats, lng=-77.43):
    """A results file with one pano per latitude: PID1..PIDn."""
    path = tmp_path / name
    path.write_text("".join(json.dumps({**_record([{"x_normalized": 0.5, "y_normalized": 0.5,
                                                     "confidence": 0.9}], pano_id=f"PID{i}"),
                                        "pano": {**_record([], pano_id=f"PID{i}")["pano"],
                                                 "lat": lat, "lng": lng}}) + "\n"
                            for i, lat in enumerate(lats, 1)))
    return path


def _live_record(path, at, endpoint=PROD, lines=None, total=None, bands=None):
    """Hand-write the submission record a campaign of `path` leaves on `endpoint`."""
    total = total if total is not None else len(path.read_text().splitlines())
    state = {"submitted_lines": lines if lines is not None else total, "labels_submitted": 7,
             "min_confidence": 0.3, "last_submission_utc": at}
    if bands:
        state["bands"] = bands
    send_to_ps.submission_record_path(str(path)).write_text(json.dumps(
        {"input_file": path.name, "total_lines": total,
         "endpoints": {send_to_ps.canonical_endpoint(endpoint): state}}))


def test_live_city_guard_refuses_to_move_panos_that_carry_live_labels(tmp_path, monkeypatch):
    """PS places a label once, at insert, so a repositioned file sent where another campaign
    already put the same panos duplicates every label on them. That is refused unless typed
    out, and the override is recorded; identical positions (a band file) pass untouched."""
    sent = _capture_posts(monkeypatch)
    live = _jsonl(tmp_path, 3)
    records = [json.loads(line) for line in live.read_text().splitlines()]
    for i, r in enumerate(records):
        r["pano"].update(lat=37.54 + i * 0.001, lng=-77.43)
    live.write_text("".join(json.dumps(r) + "\n" for r in records))
    send_to_ps.process_jsonl_file(str(live), PROD)          # results.jsonl is live on PROD
    _live_record(live, "2026-09-01T00:00:00Z")              # ...as of a known, earlier time

    same = tmp_path / "results.band.jsonl"                  # same panos, same coordinates
    same.write_text("".join(json.dumps(r) + "\n" for r in records))
    send_to_ps.check_live_positions(same, PROD)

    records[1]["pano"]["lat"] += 0.0001                     # ~11 m: one pano repositioned
    moved = tmp_path / "results.raw.jsonl"
    moved.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(ValueError, match=r"1 pano\(s\) sit at other coordinates than in results\.jsonl"
                                         r".*retired \(soft-deleted\).*--reposition-live-city"):
        send_to_ps.process_jsonl_file(str(moved), PROD)
    assert len(sent) == 3
    send_to_ps.check_live_positions(moved, TEST)            # nothing of it is live on TEST

    send_to_ps.process_jsonl_file(str(moved), PROD, reposition_live_city=True)
    assert len(sent) == 6
    state = json.loads(send_to_ps.submission_record_path(str(moved)).read_text())["endpoints"][
        send_to_ps.canonical_endpoint(PROD)]
    assert state["reposition_live_city"]["overridden"] and "results.jsonl" in state["reposition_live_city"]["reason"]
    # The newer campaign now holds the moved pano: the file that shipped it passes...
    send_to_ps.check_live_positions(moved, PROD)
    # ...and the old positions, which used to be live, are what is now refused.
    with pytest.raises(ValueError, match=r"1 pano\(s\) sit at other coordinates than in results\.raw\.jsonl"):
        send_to_ps.check_live_positions(same, PROD)

    # "Cannot compare" never reads as "nothing moves".
    live.unlink()
    with pytest.raises(ValueError, match="not present"):
        send_to_ps.check_live_positions(same, PROD)


def test_live_city_guard_newest_campaign_wins_per_pano(tmp_path):
    """Records cannot say a pano was superseded, so after a partial reposition two campaigns
    disagree on it (Richmond: results.jsonl at SfM, results.posfix3seq.raw.jsonl at raw).
    The one sent last holds the live position; the panos only the older one sent stay its."""
    old = _positioned(tmp_path, "results.jsonl", [37.540, 37.541, 37.542])
    _live_record(old, "2026-09-05T01:39:04Z")
    fix = _positioned(tmp_path, "results.fix.jsonl", [37.5401])   # PID1 moved ~11 m
    _live_record(fix, "2026-09-24T13:30:56Z")

    newest = _positioned(tmp_path, "a.jsonl", [37.5401, 37.541, 37.542])
    send_to_ps.check_live_positions(newest, PROD)
    with pytest.raises(ValueError, match=r"1 pano\(s\) sit at other coordinates than in results\.fix\.jsonl"):
        send_to_ps.check_live_positions(_positioned(tmp_path, "b.jsonl", [37.540, 37.541, 37.542]), PROD)
    # Newest by time, not by file name or order: swap the timestamps and the verdicts swap.
    _live_record(old, "2026-09-25T00:00:00Z")
    send_to_ps.check_live_positions(tmp_path / "b.jsonl", PROD)
    with pytest.raises(ValueError, match=r"1 pano\(s\) sit at other coordinates than in results\.jsonl"):
        send_to_ps.check_live_positions(newest, PROD)


def test_live_city_guard_gives_the_files_own_campaign_no_exemption(tmp_path):
    """Finding 2 of the #72 review: a file whose own campaign is live, but older than a
    sibling that moved some of its panos, must not re-POST the old positions - a later band
    sent from results.band.jsonl would have put Richmond's 72 fixed panos back at SfM."""
    band = _positioned(tmp_path, "results.band.jsonl", [37.540, 37.541])
    _live_record(band, "2026-09-22T19:03:45Z",
                 bands={"0.3-0.55": {"submitted_lines": 2, "labels_submitted": 3,
                                     "last_submission_utc": "2026-09-22T19:03:45Z"}})
    send_to_ps.check_live_positions(band, PROD)             # alone, it is the live campaign
    fix = _positioned(tmp_path, "results.fix.jsonl", [37.5401])
    _live_record(fix, "2026-09-24T13:30:56Z")
    with pytest.raises(ValueError, match=r"results\.band\.jsonl would move.*1 pano\(s\).*results\.fix\.jsonl"):
        send_to_ps.check_live_positions(band, PROD)


def test_live_city_guard_reads_a_partial_campaign_by_its_sidecar(tmp_path):
    """A campaign that sent only some lines holds only those panos; which ones is its
    sidecar's to say, and without the sidecar the guard cannot tell, so it refuses."""
    old = _positioned(tmp_path, "results.jsonl", [37.540, 37.541, 37.542])
    _live_record(old, "2026-09-05T00:00:00Z")
    newer = _positioned(tmp_path, "results.raw.jsonl", [37.5401, 37.5411, 37.5421])
    _live_record(newer, "2026-09-24T00:00:00Z", lines=1)    # interrupted after line 2
    Path(f"{newer}.submitted").write_text("2\n")

    # PID2 is live at the new position, PID1 and PID3 still at the old ones.
    send_to_ps.check_live_positions(_positioned(tmp_path, "a.jsonl", [37.540, 37.5411, 37.542]), PROD)
    with pytest.raises(ValueError, match=r"2 pano\(s\) sit at other coordinates than in results\.jsonl"):
        send_to_ps.check_live_positions(newer, PROD)        # resuming it needs the flag again

    Path(f"{newer}.submitted").unlink()
    with pytest.raises(ValueError, match=r"partial here \(1 of 3 lines\).*sidecar.*missing"):
        send_to_ps.check_live_positions(tmp_path / "a.jsonl", PROD)


def test_live_city_guard_refuses_a_tie_until_a_newer_campaign_settles_it(tmp_path):
    """Mistake: two campaigns recorded at one instant that disagree on a pano, settled by
    whichever file sorts last. Which position is live is unknown, so nothing may be sent."""
    a, b = (_positioned(tmp_path, name, [lat]) for name, lat in
            (("a.jsonl", 37.540), ("b.jsonl", 37.541)))
    for path in (a, b):
        _live_record(path, "2026-09-05T00:00:00Z")
    with pytest.raises(ValueError, match=r"at the same time \(a\.jsonl, b\.jsonl\)"):
        send_to_ps.check_live_positions(b, PROD)
    _live_record(_positioned(tmp_path, "c.jsonl", [37.541]), "2026-09-06T00:00:00Z")
    send_to_ps.check_live_positions(b, PROD)


@pytest.mark.parametrize("record", [{"endpoints": []}, {"endpoints": {PROD: {"bands": {}}}}, []])
def test_live_city_guard_refuses_beside_an_unreadable_record(tmp_path, record):
    """Mistake: a sibling record nobody can read taken as "nothing is live there"."""
    path = _positioned(tmp_path, "results.raw.jsonl", [37.540])
    (tmp_path / "results.jsonl.submission.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="not a readable submission record"):
        send_to_ps.check_live_positions(path, PROD)


# ---- PS's 409 for a pano that already holds live AI labels (SidewalkWebpage#5382)

def _response(status, body):
    import requests
    r = requests.Response()
    r.status_code, r._content = status, json.dumps(body).encode()
    return r


def _posts(monkeypatch, answers):
    """Make requests.post give these answers in turn (an exception is raised)."""
    calls, queue = [], list(answers)

    def post(url, json=None, headers=None, timeout=None):
        calls.append(json)
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(send_to_ps.requests, "post", post)
    monkeypatch.setattr(send_to_ps.time, "sleep", lambda s: None)
    return calls


def _conflict(count, pano_id="PID", label_type="CurbRamp"):
    return _response(409, {"status": "Error", "message": "m", "pano_id": pano_id,
                           "label_type": label_type, "existing_label_count": count})


def _one_line(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps(main.build_output_line(make_process_result(), make_provenance()))
                    + "\n", encoding="utf-8")
    payload = send_to_ps.transform_record(json.loads(path.read_text(encoding="utf-8")))
    return path, payload["pano"]["pano_id"], len(payload["labels"])


def _read_timeout():
    return send_to_ps.requests.exceptions.ReadTimeout("slow")


def _ps_500():
    return _response(500, {"status": "Error", "message": "Failed to save AI label data."})


@pytest.mark.parametrize("earlier", [
    lambda: [_read_timeout()],
    lambda: [send_to_ps.requests.exceptions.ConnectionError("Connection aborted.")],
    lambda: [_response(502, {})],                       # a proxy's, so PS may have saved
    lambda: [_response(500, {"message": "other"})],     # a 500, but not PS's failed write
    # A later attempt that saved nothing does not settle the first one.
    lambda: [_read_timeout(), _ps_500()],
    lambda: [_read_timeout(), send_to_ps.requests.exceptions.ConnectTimeout("never left")],
], ids=["read-timeout", "dropped", "proxy-502", "other-500", "timeout-then-ps-500",
        "timeout-then-no-connection"])
def test_409_after_an_unclear_attempt_means_it_was_saved(tmp_path, monkeypatch, earlier):
    path, pid, n = _one_line(tmp_path)
    assert n
    answers = earlier() + [_conflict(n, pid)]
    calls = _posts(monkeypatch, answers)
    send_to_ps.process_jsonl_file(str(path), "https://ps.example/ai")
    assert len(calls) == len(answers)
    assert send_to_ps.load_submitted_lines(tmp_path / "results.jsonl.submitted") == {1}


@pytest.mark.parametrize("answers", [
    lambda pid, n: [_conflict(n, pid)],                                       # no earlier attempt
    lambda pid, n: [send_to_ps.requests.exceptions.ConnectTimeout("never left"),
                    _conflict(n, pid)],                                       # nothing was sent
    lambda pid, n: [send_to_ps.requests.exceptions.SSLError("bad certificate"),
                    _conflict(n, pid)],                                       # nor here
    lambda pid, n: [_ps_500(), _conflict(n, pid)],                            # PS rolled back
])
def test_any_other_409_is_not_counted_as_sent(tmp_path, monkeypatch, capsys, answers):
    path, pid, n = _one_line(tmp_path)
    calls = _posts(monkeypatch, answers(pid, n))
    send_to_ps.process_jsonl_file(str(path), "https://ps.example/ai")
    assert (tmp_path / "results.jsonl.submitted").read_bytes() == b""      # no mark stays
    assert "already holds live AI labels" in capsys.readouterr().out
    assert all("overwrite" not in c for c in calls)


@pytest.mark.parametrize("answers", [
    lambda n: [_read_timeout(), _conflict(n + 1, "PID2")],                    # other labels
    lambda n: [_read_timeout(), _conflict(n, "OTHER")],                       # other pano
    lambda n: [_read_timeout(), _conflict(float(n), "PID2")],                 # not a count
    lambda n: [_response(502, {}), _conflict(n, "PID2", "Crosswalk")],        # other type
    lambda n: [_read_timeout(), _response(409, {"message": "m"})],            # names nothing
    lambda n: [_read_timeout(), _ps_500(), _response(409, {})],               # not settled between
])
@pytest.mark.parametrize("live", [True, False])
def test_an_unclear_attempt_then_a_409_that_does_not_match_keeps_the_mark(tmp_path, monkeypatch,
                                                                          answers, live):
    """Mistake: taking the 409's "nothing written" for the whole send. The first attempt may be
    what is live, and an empty sidecar would say that the line never went."""
    path, sidecar = _jsonl(tmp_path, 3), tmp_path / "results.jsonl.submitted"
    calls = _posts(monkeypatch, [_response(200, {}), *answers(1)])
    with pytest.raises(ValueError, match=r"(?s)Line 2: .*409.*pano PID2.*may or may not.*pano_x"
                                         r".*change '2\?' to '2'.*delete it") as stopped:
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert "overwrite=true" in str(stopped.value)
    assert len(calls) == 1 + len(answers(1)) and all("overwrite" not in c for c in calls)
    assert sidecar.read_text() == "1\n2?\n"
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 1

    # The next run sends nothing until a person has looked, not even with the override.
    calls = _posts(monkeypatch, [])
    for ignore_guard in (False, True):
        with pytest.raises(ValueError, match="pano PID2.*may or may not.*pano_x"):
            send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=ignore_guard)
    assert calls == [] and sidecar.read_text() == "1\n2?\n"

    # Each way on that it names. Not this line's: the 409 comes again, first, and the run goes on.
    sidecar.write_text("1\n2\n" if live else "1\n")
    calls = _posts(monkeypatch, ([] if live else [_conflict(5, "PID2")]) + [_response(200, {})])
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert [c["pano"]["pano_id"] for c in calls] == ([] if live else ["PID2"]) + ["PID3"]
    assert sidecar.read_text() == ("1\n2\n3\n" if live else "1\n3\n")
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == (3 if live else 2)


def _raised_by_requests(monkeypatch, connect, proxy=None):
    """The exception a real requests POST raises when opening its socket does ``connect()``
    (raise, or return a socket). The stub keeps it off the network."""
    monkeypatch.setattr("urllib3.util.connection.create_connection", lambda *a, **k: connect())
    session = send_to_ps.requests.Session()
    session.trust_env = False   # no proxy from the caller's environment
    session.proxies = {"http": proxy} if proxy else {}
    with pytest.raises(send_to_ps.requests.exceptions.RequestException) as failed:
        session.post("http://ps.example/ai", json={}, timeout=0.2)
    return failed.value


def _raiser(error):
    def connect():
        raise error
    return connect


_REFUSED = _raiser(ConnectionRefusedError(61, "Connection refused"))
_NO_SUCH_HOST = _raiser(socket.gaierror(8, "nodename nor servname provided"))


@pytest.mark.parametrize("reply, connect, proxy, sent", [
    (None, _REFUSED, None, False),
    (None, _NO_SUCH_HOST, None, False),
    (None, _REFUSED, "http://proxy.example", False),
    (None, _NO_SUCH_HOST, "http://proxy.example", False),
    (None, _raiser(socket.timeout("timed out")), "http://proxy.example", False),
    (b"not TLS", None, "https://proxy.example", False),
    # Once connected, the proxy may have passed the request on before it went quiet.
    (b"", None, "http://proxy.example", True),
    (None, None, "http://proxy.example", True),
], ids=["refused", "dns", "proxy-refused", "proxy-dns", "proxy-connect-timeout", "proxy-tls",
        "proxy-dropped", "proxy-read-timeout"])
def test_a_409_after_a_failed_connection(tmp_path, monkeypatch, reply, connect, proxy, sent):
    """Counted as sent only if the request may have left. ``reply`` is what a connected
    proxy sends before it closes; None means it stays silent."""
    ours, theirs = socket.socketpair()
    with ours, theirs:
        if reply is not None:
            theirs.sendall(reply)
            theirs.shutdown(socket.SHUT_WR)
        error = _raised_by_requests(monkeypatch, connect or (lambda: ours), proxy)
    path, pid, n = _one_line(tmp_path)
    calls = _posts(monkeypatch, [error, _conflict(n, pid)])
    send_to_ps.process_jsonl_file(str(path), "https://ps.example/ai")
    assert len(calls) == 2
    sidecar = send_to_ps.load_submitted_lines(tmp_path / "results.jsonl.submitted")
    assert bool(sidecar) == sent


def test_a_409_that_does_not_name_this_type_is_not_ours():
    """Mistake: taking a 409 about the pano's CurbRamp labels, or a body nobody can read, as
    proof that this Crosswalk payload was saved: the line is marked sent and never goes."""
    payload = {"pano": {"pano_id": "PID"}, "label_type": "Crosswalk", "labels": [{}]}
    assert send_to_ps.landed_on_earlier_attempt(_conflict(1, label_type="Crosswalk"), payload)
    not_json = _response(409, {})
    not_json._content = b"<html>Conflict</html>"
    no_type = _response(409, {"pano_id": "PID", "existing_label_count": 1})
    for answer in (_conflict(1), _response(409, {"pano_id": "PID"}), no_type, _response(409, []),
                   not_json):
        assert send_to_ps.landed_on_earlier_attempt(answer, payload) is False


def test_a_409_never_matches_zero_labels_or_a_boolean_count():
    payload = {"pano": {"pano_id": "PID"}, "labels": []}
    assert not send_to_ps.landed_on_earlier_attempt(_conflict(0), payload)
    payload["labels"] = [{}]
    assert not send_to_ps.landed_on_earlier_attempt(_conflict(True), payload)   # True == 1


def _live_at_055(tmp_path, monkeypatch):
    """A file whose 0.55 campaign is complete on PROD, and the list later POSTs land in."""
    path = _banded_jsonl(tmp_path, 6)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55)
    del sent[:]
    return path, sent


BAND = {"min_confidence": 0.3, "max_confidence": 0.55}


@pytest.mark.parametrize("ignore_guard", [False, True])
def test_a_band_is_refused_before_the_first_post(tmp_path, monkeypatch, ignore_guard):
    """PS v11.19.0+ would take it only on panos without labels and 409 the rest. The general
    guard override does not cover it: that one is about the record and the sidecar."""
    path, sent = _live_at_055(tmp_path, monkeypatch)
    before = _read_record(tmp_path)
    with pytest.raises(ValueError, match=r"v11\.19\.0.*--allow-band-old-server"):
        send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=ignore_guard, **BAND)
    assert sent == []
    assert _read_record(tmp_path) == before
    assert not list(tmp_path.glob("*.band-*"))


def test_a_band_left_partway_is_refused_without_the_override(tmp_path, monkeypatch):
    """The state a band stopped by a 409 is left in: its sidecar and record entry exist."""
    path, sent = _live_at_055(tmp_path, monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=1, allow_band_old_server=True, **BAND)
    band_sidecar = tmp_path / "results.jsonl.band-0.3-0.55.submitted"
    assert send_to_ps.load_submitted_lines(band_sidecar) == {1}
    before = _read_record(tmp_path)
    del sent[:]
    with pytest.raises(ValueError, match="--allow-band-old-server"):
        send_to_ps.process_jsonl_file(str(path), PROD, **BAND)
    assert sent == []
    assert send_to_ps.load_submitted_lines(band_sidecar) == {1}
    assert _read_record(tmp_path) == before


def test_a_capped_band_is_refused_without_the_override(tmp_path, monkeypatch):
    path, sent = _live_at_055(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="--allow-band-old-server"):
        send_to_ps.process_jsonl_file(str(path), PROD, limit=1, **BAND)
    assert sent == []


def test_the_command_line_refuses_a_band_without_the_override(tmp_path, monkeypatch):
    path, sent = _live_at_055(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.argv", ["send_to_ps.py", str(path), "--endpoint", PROD,
                                     "--min-confidence", "0.3", "--max-confidence", "0.55"])
    with pytest.raises(SystemExit, match="--allow-band-old-server"):
        send_to_ps.main()
    assert sent == []


def test_a_band_dry_run_prints_its_plan_and_says_the_send_would_be_refused(
        tmp_path, monkeypatch, capsys):
    path, sent = _live_at_055(tmp_path, monkeypatch)
    capsys.readouterr()
    send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True, **BAND)
    out = capsys.readouterr().out
    assert out.count("a real run would REFUSE") == 2       # before the payloads and after them
    assert "--allow-band-old-server" in out
    assert out.count('"confidence": 0.4') == 3             # the whole plan is still there
    send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True, allow_band_old_server=True,
                                  **BAND)
    assert "would REFUSE" not in capsys.readouterr().out
    assert sent == []


def test_the_old_server_override_reaches_the_band_and_is_recorded_on_it(tmp_path, monkeypatch):
    path, sent = _live_at_055(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.argv", ["send_to_ps.py", str(path), "--endpoint", PROD,
                                     "--min-confidence", "0.3", "--max-confidence", "0.55",
                                     "--allow-band-old-server"])
    send_to_ps.main()
    assert [p["pano"]["pano_id"] for p in sent] == ["PID1", "PID3", "PID5"]
    state = _read_record(tmp_path)["endpoints"][PROD]
    override = state["bands"]["0.3-0.55"]["old_server_override"]
    assert override["overridden"] is True and override["at_utc"]
    assert "v11.19.0" in override["reason"]
    assert "old_server_override" not in state              # the base campaign needed none


def test_a_band_stops_at_the_first_409(tmp_path, monkeypatch):
    path = _banded_jsonl(tmp_path, 6)
    ok = SimpleNamespace(status_code=200, ok=True, text="")
    with monkeypatch.context() as m:
        m.setattr(send_to_ps, "send_to_project_sidewalk", lambda *a, **k: ok)
        send_to_ps.process_jsonl_file(str(path), "https://ps.example/ai", min_confidence=0.55)
    calls = _posts(monkeypatch, [_conflict(1)] * 6)
    with pytest.raises(ValueError, match="overwrite=true"):
        send_to_ps.process_jsonl_file(str(path), "https://ps.example/ai",
                                      min_confidence=0.3, max_confidence=0.55,
                                      allow_band_old_server=True)
    assert len(calls) == 1


def test_a_band_never_reads_a_409_as_its_own_earlier_attempt(tmp_path, monkeypatch, capsys):
    """PID1 holds one base label and the band sends one: after a timeout that left
    nothing saved, the 409 names one label. That is the base label, not the band's."""
    path = _banded_jsonl(tmp_path, 6)
    ok = SimpleNamespace(status_code=200, ok=True, text="")
    with monkeypatch.context() as m:
        m.setattr(send_to_ps, "send_to_project_sidewalk", lambda *a, **k: ok)
        send_to_ps.process_jsonl_file(str(path), "https://ps.example/ai", min_confidence=0.55)
    calls = _posts(monkeypatch, [send_to_ps.requests.exceptions.ReadTimeout("slow"),
                                 _conflict(1, "PID1")])
    with pytest.raises(ValueError, match="overwrite=true"):
        send_to_ps.process_jsonl_file(str(path), "https://ps.example/ai",
                                      min_confidence=0.3, max_confidence=0.55,
                                      allow_band_old_server=True)
    assert len(calls) == 2
    assert '"existing_label_count": 1' in capsys.readouterr().out   # the server's own words
    band_sidecar = tmp_path / "results.jsonl.band-0.3-0.55.submitted"
    assert not send_to_ps.load_submitted_lines(band_sidecar)


def test_a_band_409_that_does_not_match_after_an_unclear_attempt_keeps_the_mark(tmp_path, monkeypatch):
    path, _ = _live_at_055(tmp_path, monkeypatch)
    monkeypatch.undo()
    calls = _posts(monkeypatch, [_read_timeout(), _conflict(2, "PID1")])
    with pytest.raises(ValueError, match="(?s)overwrite=true.*labels of the 0.3-0.55 band"):
        send_to_ps.process_jsonl_file(str(path), PROD, allow_band_old_server=True, **BAND)
    assert len(calls) == 2
    assert Path(f"{path}.band-0.3-0.55.submitted").read_text() == "1?\n"


# --- A send that cannot be written down -------------------------------------------------
# PS has the labels once it answers 200, and only the sidecar and the record remember that.

class _Killed(BaseException):
    """SIGKILL or a power cut: nothing in the program handles it."""


class _Disk:
    """The real sidecars, with the I/O steps of a run counted: each sidecar write, truncate and
    fsync, and each POST before (even if not asked) and after it lands. Step `at` raises
    `error`; with `full`, every later write, truncate, fsync and record write fails too, and a
    failing write still leaves its first byte behind."""

    def __init__(self, monkeypatch, at, error, full=False):
        self.at, self.error, self.full, self.steps, self.landed = at, error, full, [], []
        real_open, real_replace = send_to_ps.open_sidecar, send_to_ps.os.replace
        real_fsync = send_to_ps.os.fsync
        monkeypatch.setattr(send_to_ps, "open_sidecar", lambda p: _DiskFile(self, real_open(p)))
        monkeypatch.setattr(send_to_ps.os, "fsync",
                            lambda fd: (self.step("fsync"), real_fsync(fd)))
        monkeypatch.setattr(send_to_ps.os, "replace", lambda a, b: (
            self.step("record") if self.full and self.at < len(self.steps) else None,
            real_replace(a, b)))
        monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk", self.post)

    def step(self, name):
        self.steps.append(name)
        n = len(self.steps) - 1
        if n == self.at or (self.full and n > self.at and name != "post"):
            raise self.error

    def post(self, payload, url, key=None):
        if not isinstance(self.error, OSError):     # Ctrl-C or a kill during the POST
            self.step("post")
        self.landed.append((payload["pano"]["pano_id"], payload.get("label_type")))
        if not isinstance(self.error, OSError):
            self.step("post")
        return SimpleNamespace(status_code=200, ok=True, text="")


class _DiskFile:
    def __init__(self, disk, file):
        self.disk, self.file = disk, file
        self.seek, self.read, self.fileno = file.seek, file.read, file.fileno

    def write(self, data):
        try:
            self.disk.step("write")
        except BaseException:
            if self.disk.full:
                self.file.write(data[:1] if len(data) > 1 else b"")
            raise
        return self.file.write(data)

    def truncate(self, size):
        self.disk.step("truncate")
        return self.file.truncate(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()


FAILURES = {"one failed step": (OSError(28, "No space left on device"), False),
            "full disk": (OSError(28, "No space left on device"), True),
            "Ctrl-C": (KeyboardInterrupt(), False), "kill": (_Killed(), False),
            "kill mid-write": (_Killed(), True)}


@pytest.mark.parametrize("failure", FAILURES)
def test_no_failure_sends_a_line_twice_or_never(tmp_path, monkeypatch, failure):
    """The rule of the sidecar, tried at every step of a run: the re-run either goes on by
    itself or refuses and sends nothing, and a person who does what the refusal says ends with
    every pano live exactly once. The override must not get past that refusal."""
    error, full = FAILURES[failure]
    count = 11                                   # two-digit line numbers can be cut to one
    with monkeypatch.context() as m:
        (tmp_path / "count").mkdir()
        disk = _Disk(m, -1, error)
        send_to_ps.process_jsonl_file(str(_jsonl(tmp_path / "count", count)), PROD)
        steps = len(disk.steps)
    refused = 0
    for at in [*range(6), *range(steps - 12, steps)]:
        run = tmp_path / str(at)
        run.mkdir()
        path, sidecar = _jsonl(run, count), run / "results.jsonl.submitted"
        with monkeypatch.context() as m:
            disk = _Disk(m, at, error, full)
            message = ""
            try:
                send_to_ps.process_jsonl_file(str(path), PROD)
            except ValueError as e:
                message = str(e)
            except (SystemExit, _Killed):
                pass
        live = [int(pano_id[3:]) for pano_id, _ in disk.landed]
        said_live = re.search(r"Line (\d+) WAS SENT", message)
        assert said_live is None or int(said_live[1]) == live[-1]
        assert not re.search(rf"Line ({'|'.join(map(str, live)) or 'x'}) was NOT sent", message)
        with monkeypatch.context() as m:
            again = _Disk(m, -1, error)
            try:
                send_to_ps.process_jsonl_file(str(path), PROD)
            except ValueError as e:
                refused += 1
                assert again.landed == []
                with pytest.raises(ValueError, match="may or may not be live|line was not sent"):
                    send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=True)
                *whole, last = sidecar.read_text().split()
                named = re.search(r"line (\d+) of .*\(pano PID(\d+)\)", str(e))
                assert bool(named) == bool(re.fullmatch(r"\d+\?", last))
                assert set(last) & {"?"}                        # never the bare "1" of "11"
                sidecar.write_text("".join(f"{n}\n" for n in whole)
                                   + (f"{named[1]}\n" if named and int(named[2]) in live else ""))
                send_to_ps.process_jsonl_file(str(path), PROD)
        live += [int(pano_id[3:]) for pano_id, _ in again.landed]
        assert live == list(range(1, count + 1)), (at, disk.steps[-3:])
        # A blank line may stay where only the cut after a settled line failed.
        assert [l for l in sidecar.read_text().split("\n") if l] == [str(n) for n in live]
    assert refused or failure == "one failed step"


def test_a_mark_that_only_half_fits_is_cut_back(tmp_path, monkeypatch, capsys):
    """Mistake: leaving the start of a mark behind when the disk fills, so that a person has to
    settle a line that was never sent."""
    from contextlib import closing
    path = _jsonl(tmp_path, 3)
    sent = _capture_posts(monkeypatch)
    real_open = send_to_ps.open_sidecar

    def small_disk(sidecar_path):
        file = real_open(sidecar_path)
        return SimpleNamespace(
            seek=file.seek, read=file.read, fileno=file.fileno, truncate=file.truncate,
            close=file.close,
            write=lambda data: file.write(data[:1] if data == b"2?\n" else data))
    with monkeypatch.context() as m:
        m.setattr(send_to_ps, "open_sidecar", lambda p: closing(small_disk(p)))
        with pytest.raises(ValueError, match=r"Line 2 was NOT sent.*does not end in a line with"):
            send_to_ps.process_jsonl_file(str(path), PROD)
    assert (tmp_path / "results.jsonl.submitted").read_text() == "1\n"
    capsys.readouterr()
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert [p["pano"]["pano_id"] for p in sent] == ["PID1", "PID2", "PID3"]
    out = capsys.readouterr().out
    assert "Failed to send" not in out and "Errors encountered:            0" in out


def test_a_failed_post_leaves_no_mark_and_the_run_goes_on(tmp_path, monkeypatch):
    """Mistake: leaving "2?" behind a POST the server refused, which would ask a person about
    a line that is certainly not live."""
    path = _jsonl(tmp_path, 4)
    during = []

    def post(payload, url, key=None):
        during.append((tmp_path / "results.jsonl.submitted").read_text())
        if payload["pano"]["pano_id"] == "PID2":
            return None
        if payload["pano"]["pano_id"] == "PID3":
            raise send_to_ps.LiveLabelsConflict("409")
        return SimpleNamespace(status_code=200, ok=True, text="")
    monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk", post)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert during == ["1?\n", "1\n2?\n", "1\n3?\n", "1\n4?\n"]
    assert (tmp_path / "results.jsonl.submitted").read_text() == "1\n4\n"


def _refused():
    from urllib3.exceptions import MaxRetryError, NewConnectionError
    return send_to_ps.requests.exceptions.ConnectionError(
        MaxRetryError(None, "/", NewConnectionError(None, "refused")))


@pytest.mark.parametrize("answers, stops", [
    (lambda: [_read_timeout(), _refused(), _refused()], True),     # saved, then a restart
    (lambda: [_read_timeout()] * 3, True),
    (lambda: [_read_timeout(), _response(401, {})], True),         # the 401 is the retry's
    (lambda: [_response(502, {})] * 3, True),
    (lambda: [RuntimeError("anything else")], True),
    (lambda: [_refused()] * 3, False),
    (lambda: [_ps_500()] * 3, False),
    (lambda: [_response(400, {})], False),
    (lambda: [send_to_ps.requests.exceptions.InvalidJSONError("NaN")] * 3, False),
    (lambda: [_conflict(7, "PID2")], False)])
def test_a_post_that_may_have_landed_stops_the_run(tmp_path, monkeypatch, capsys, answers, stops):
    """Mistakes: taking "no answer" for "not saved", so the re-run sends the pano again (or is
    refused it for good); settling its mark by line 1's answer; and stopping a run over a POST
    that certainly saved nothing."""
    path = _jsonl(tmp_path, 3)
    calls = _posts(monkeypatch, [_response(200, {}), *answers(), _response(200, {})])
    if stops:
        with pytest.raises(ValueError, match=r"Line 2: .*line 2 of .*pano PID2.*may or may not"):
            send_to_ps.process_jsonl_file(str(path), PROD)
        assert len(calls) == 1 + len(answers())                    # line 3 was not tried
        assert (tmp_path / "results.jsonl.submitted").read_text() == "1\n2?\n"
    else:
        send_to_ps.process_jsonl_file(str(path), PROD)
        assert _sidecar(tmp_path) == {1, 3}
    assert re.search(rf"Successfully processed: +{1 if stops else 2} ", capsys.readouterr().out)


@pytest.mark.parametrize("pilot", [0, 1])
@pytest.mark.parametrize("landed", [False, True])
def test_settling_a_mark_beside_another_server_sends_each_pano_once(tmp_path, monkeypatch, pilot,
                                                                    landed):
    """Mistake: a second refusal that tells the person who settled the mark to move the sidecar
    aside. Line 2 of 3 is in flight at the kill; `pilot` lines are in this server's record."""
    path, sidecar = _jsonl(tmp_path, 3), tmp_path / "results.jsonl.submitted"
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), TEST)
    sidecar.rename(tmp_path / "staging")
    del sent[:]
    if pilot:
        send_to_ps.process_jsonl_file(str(path), PROD, limit=pilot)
    del sent[:]
    sidecar.write_text("1\n2?\n")
    live = ["PID1"] + ["PID2"] * landed
    with pytest.raises(ValueError, match="line 2 of"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    sidecar.write_text("1\n2\n" if landed else "1\n")
    kw = {}
    if len(live) > pilot:
        with pytest.raises(ValueError, match="leave the sidecar where it is .*pass --ignore-submission"
                                             f'-guard .*raises "submitted_lines" .*from {pilot} to'):
            send_to_ps.process_jsonl_file(str(path), PROD)
        kw = {"ignore_guard": True}
    send_to_ps.process_jsonl_file(str(path), PROD, **kw)
    assert live + [p["pano"]["pano_id"] for p in sent] == ["PID1", "PID2", "PID3"]
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 3


def test_the_override_credits_lines_that_are_all_in_the_sidecar(tmp_path, monkeypatch, capsys):
    """Mistake: an override run with nothing left to send that writes no record, so the same
    refusal comes back for good and the finished campaign is in no record of this server."""
    path, sidecar = _jsonl(tmp_path, 3), tmp_path / "results.jsonl.submitted"
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), TEST)
    test_state = _read_record(tmp_path)["endpoints"][TEST]
    del sent[:]                              # 1 and 2 landed on PROD, 3 was settled by hand
    with pytest.raises(ValueError, match="says only 0 went to"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert PROD not in _read_record(tmp_path)["endpoints"]
    send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=True)
    assert "on your word: submitted_lines from 0 to 3" in capsys.readouterr().out
    states = _read_record(tmp_path)["endpoints"]
    assert states[TEST] == test_state
    assert (states[PROD]["submitted_lines"], states[PROD]["labels_submitted"]) == (3, 3)
    assert states[PROD]["credited_by_hand"]["submitted_lines"] == "from 0 to 3"
    assert [c["lines"] for c in position_check.campaigns_for(tmp_path, PROD)[0]] == [3]
    send_to_ps.process_jsonl_file(str(path), PROD)          # and no refusal any more
    assert sent == [] and sidecar.read_text() == "1\n2\n3\n"
    assert _read_record(tmp_path)["endpoints"] == states


def test_the_override_credits_nothing_behind_another_refusal(tmp_path, monkeypatch):
    """Mistakes: reading an override of ANOTHER refusal (here the threshold) as an answer to
    whose the lines are; and one that answers it also sending a repeated pano twice."""
    path, sidecar = _jsonl(tmp_path, 3), tmp_path / "results.jsonl.submitted"
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), TEST)
    sidecar.unlink()
    send_to_ps.process_jsonl_file(str(path), PROD, limit=1)
    sidecar.write_text("1\n2\n3\n")
    before = _read_record(tmp_path)
    with pytest.raises(ValueError, match="holds labels down to"):
        send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.2)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.2, ignore_guard=True)
    assert _read_record(tmp_path) == before

    (tmp_path / "twice").mkdir()
    path = _repeating(tmp_path / "twice", ["A", "B", "A"])
    send_to_ps.process_jsonl_file(str(path), TEST, ignore_guard=True)
    Path(f"{path}.submitted").write_text("1\n")                    # killed on PROD, older code
    del sent[:]
    with pytest.raises(ValueError, match=r"add the line number\(s\) 3 .*Not on this run"):
        send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=True)
    assert sent == []


def test_a_mark_says_what_to_look_for(tmp_path, monkeypatch):
    """Mistakes: a line that sends no labels "looked for" on the server, where it can never be
    found; and the base labels of a pano taken for its band's."""
    path = _jsonl(tmp_path, 1)
    path.write_text(path.read_text() + json.dumps(_record([], pano_id="EMPTY")) + "\n")
    _capture_posts(monkeypatch)
    sidecar = tmp_path / "results.jsonl.submitted"
    for text, message in (("1?\n", "AI CurbRamp labels on the server .* sends up to 1. If they are "
                                    "there, change '1\\?' to '1'"),
                          ("1\n2?\n", "has no CurbRamp labels to send.*delete '2\\?'")):
        sidecar.write_text(text)
        with pytest.raises(ValueError, match=message):
            send_to_ps.process_jsonl_file(str(path), PROD)

    (tmp_path / "band").mkdir()
    path, _ = _live_at_055(tmp_path / "band", monkeypatch)
    Path(f"{path}.band-0.3-0.55.submitted").write_text("1?\n")
    with pytest.raises(ValueError, match="CurbRamp labels of the 0.3-0.55 band on .*other AI labels "
                                         "there don't count"):
        send_to_ps.process_jsonl_file(str(path), PROD, allow_band_old_server=True, **BAND)


def test_an_interrupted_run_that_cannot_read_its_sidecar_writes_its_record(tmp_path, monkeypatch):
    """Mistake: a bare OSError on the way out of a Ctrl-C, with no record. A dry run looks at no
    sidecar and ends as interrupted."""
    path, sidecar = _jsonl(tmp_path, 3), tmp_path / "results.jsonl.submitted"
    sent = _capture_posts(monkeypatch)
    real, interrupted = send_to_ps._sidecar_lines, []

    def interrupt(payload):
        if len(sent) == 1:
            interrupted.append(True)
            raise KeyboardInterrupt

    def unreadable(sidecar_path):
        if interrupted:
            raise OSError(5, "Input/output error")
        return real(sidecar_path)
    monkeypatch.setattr(send_to_ps, "check_source_metadata_size", interrupt)
    monkeypatch.setattr(send_to_ps, "_sidecar_lines", unreadable)
    with pytest.raises(ValueError, match="Input/output error"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 1

    monkeypatch.setattr(send_to_ps, "_sidecar_lines", real)
    sidecar.write_text("2?\n")
    with pytest.raises(SystemExit) as excinfo:
        send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True)
    assert excinfo.value.code == 130


def test_a_sent_line_that_cannot_be_settled_stops_the_run(tmp_path, monkeypatch):
    """Mistakes: going on past it, advising to remove it, or counting it in the record: a person
    who then finds nothing to look for deletes it, and the sidecar reads as a truncated one."""
    path = _jsonl(tmp_path, 3)
    with monkeypatch.context() as m:
        disk = _Disk(m, 9, OSError(5, "Input/output error"))    # 0-5: line 1; 6-8: "2?"
        with pytest.raises(ValueError, match=r"Line 2 WAS SENT.*only 2, not '2\?'") as refusal:
            send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(disk.landed) == 2 and "ignore-submission-guard" not in str(refusal.value)
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 1


def test_two_senders_on_one_sidecar_stop(tmp_path, monkeypatch):
    """Mistake: settling whatever line is last, which is then another process's."""
    path = _jsonl(tmp_path, 3)

    def post(payload, url, key=None):
        with open(tmp_path / "results.jsonl.submitted", "a") as f:
            f.write("3?\n")
        return SimpleNamespace(status_code=200, ok=True, text="")
    monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk", post)
    with pytest.raises(ValueError, match="Line 1 WAS SENT.*another process"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert (tmp_path / "results.jsonl.submitted").read_text() == "1?\n3?\n"


def test_a_sidecar_line_added_without_its_newline_refuses(tmp_path, monkeypatch, capsys):
    """Mistake: reading the "2" that a full disk left of "23" as line 2, or appending the next
    number to it. A dry run ignores it, as it does a line in flight, and stays usable."""
    path = _jsonl(tmp_path, 3)
    sent = _capture_posts(monkeypatch)
    sidecar = tmp_path / "results.jsonl.submitted"
    for text, message in (
            ("1\n2", "ends in '2' with no newline"), ("1\n2?", r"line 2 of .*'2\?'"),
            ("2?\r\n3\r\n", "line 2 of"), ("2? \n", "line 2 of"),
            *((f"{odd}\n", "which is no line number of") for odd in (
                "?", "2??", "2 ?", "1\r2", "0?", "\u00b2?", "9?", "x"))):
        sidecar.write_bytes(text.encode())
        for ignore_guard in (False, True):
            with pytest.raises(ValueError, match=message):
                send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=ignore_guard)
        assert sent == [] and sidecar.read_bytes() == text.encode()
        if "?" in text:                              # as send_to_ps.py read it before the mark
            with pytest.raises(ValueError):
                {int(line) for line in open(sidecar) if line.strip()}
            with pytest.raises(ValueError, match=r"jsonl\.submitted has a line '.*settle it"):
                position_check._read_sidecar(sidecar)
        send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True)
        assert "PID2" in capsys.readouterr().out


def test_a_full_disk_names_the_line_and_hands_over_the_record(tmp_path, monkeypatch, capsys):
    """Mistake: reporting only one of the two files that a full disk refused."""
    path = _jsonl(tmp_path, 3)
    _Disk(monkeypatch, 9, OSError(28, "No space left on device"), full=True)
    with pytest.raises(ValueError, match=r"Line 2 WAS SENT.* ALSO: .*submission\.json could not"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    out = capsys.readouterr().out
    assert '"submitted_lines": 1' in out and "Processing complete" not in out


def test_a_record_that_cannot_be_written_is_handed_over(tmp_path, monkeypatch, capsys):
    """Mistake: ending with a bare traceback (or "complete") while the only account of what is
    live on which server was lost. A re-run of a finished file never rewrites it."""
    path = _jsonl(tmp_path, 2)
    _capture_posts(monkeypatch)
    record_path = tmp_path / "results.jsonl.submission.json"

    def full(src, dst):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as broken:
        broken.setattr(send_to_ps.os, "replace", full)
        with pytest.raises(ValueError, match="results.jsonl.submission.json") as refusal:
            send_to_ps.process_jsonl_file(str(path), PROD)
    assert "ignore-submission-guard" not in str(refusal.value)
    assert _sidecar(tmp_path) == {1, 2}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["results.jsonl",
                                                          "results.jsonl.submitted"]
    # What it printed IS the record: saved by hand, the next run reads the campaign as done.
    out = capsys.readouterr().out
    record_path.write_text(out[out.index("\n{\n") + 1:out.index("\n}\n") + 3])
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 2
    send_to_ps.process_jsonl_file(str(path), PROD)


def test_a_read_error_midway_still_writes_the_record(tmp_path, monkeypatch):
    """Mistake: returning quietly on a read error, with lines live and no record of the server."""
    path = _jsonl(tmp_path, 3)
    _capture_posts(monkeypatch)

    class Broken:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

        def __iter__(self):
            yield next(self.f)
            raise OSError(5, "Input/output error")
    real_stack = send_to_ps.ExitStack.enter_context
    monkeypatch.setattr(send_to_ps.ExitStack, "enter_context", lambda stack, f: real_stack(
        stack, Broken(f) if str(getattr(f, "name", "")) == str(path) else f))
    with pytest.raises(ValueError, match="Input/output error"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 1


def test_a_band_line_that_cannot_be_marked_was_not_sent(tmp_path, monkeypatch):
    """Mistakes: saying that an empty band line was sent, carrying on past it, or losing the
    record of a band run whose every line was empty."""
    path, _ = _live_at_055(tmp_path, monkeypatch)
    disk = _Disk(monkeypatch, 6, OSError(28, "No space left on device"))
    with pytest.raises(ValueError, match="Line 2 was NOT sent"):  # nothing in the band
        send_to_ps.process_jsonl_file(str(path), PROD, allow_band_old_server=True, **BAND)
    assert len(disk.landed) == 1
    band = _read_record(tmp_path)["endpoints"][PROD]["bands"]["0.3-0.55"]
    assert band["submitted_lines"] == 1
    disk.at = -1
    send_to_ps.process_jsonl_file(str(path), PROD, allow_band_old_server=True, limit=1, **BAND)
    assert len(disk.landed) == 1
    band = _read_record(tmp_path)["endpoints"][PROD]["bands"]["0.3-0.55"]
    assert band["submitted_lines"] == 2


# --- One pano on two lines ---------------------------------------------------------------

def _repeating(tmp_path, pano_ids):
    path = tmp_path / "results.jsonl"
    path.write_text("")
    _append_records(path, pano_ids)
    return path


def test_a_pano_on_two_lines_refuses_before_the_first_post(tmp_path, monkeypatch, capsys):
    """Mistake: checking for repeats only in an append, so a file whose first run repeated a
    pano (a lost already_processed.txt) inserts that pano's labels twice."""
    path = _repeating(tmp_path, ["A", "B", "A", "C", "B", "A"])
    sent = _capture_posts(monkeypatch)
    with pytest.raises(ValueError, match=r"2 pano\(s\).*A \(lines 1, 3, 6\), B \(lines 2, 5\)"
                                         r".*without line\(s\) 3, 5, 6 ") as refusal:
        send_to_ps.process_jsonl_file(str(path), PROD, limit=1)
    assert sent == [] and not (tmp_path / "results.jsonl.submitted").exists()
    assert "--ignore-submission-guard overrides" in str(refusal.value)

    send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True)
    assert "a real run would REFUSE: 2 pano(s)" in capsys.readouterr().out
    send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=True)
    assert len(sent) == 6


@pytest.mark.parametrize("elsewhere", [False, True])
def test_a_half_sent_campaign_with_repeats_can_finish(tmp_path, monkeypatch, elsewhere):
    """Mistake: a refusal with no way on. A started campaign cannot drop lines (the record
    holds the file's hash), so its repeats are marked done by hand instead, and every pano
    goes out once -- also when a test server has a count, which the sidecar guard compares."""
    path = _repeating(tmp_path, ["A", "B", "A", "C", "B"])
    sent = _capture_posts(monkeypatch)
    if elsewhere:
        send_to_ps.process_jsonl_file(str(path), TEST, ignore_guard=True)
        (tmp_path / "results.jsonl.submitted").rename(tmp_path / "staging")
        del sent[:]
    send_to_ps.process_jsonl_file(str(path), PROD, limit=1, ignore_guard=True)   # as older code
    with pytest.raises(ValueError, match=r"add the line number\(s\) 3, 5 to .*submitted"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 1

    with open(tmp_path / "results.jsonl.submitted", "a") as f:
        f.write("3\n5\n")
    if elsewhere:
        with pytest.raises(ValueError, match="you added them by hand as a refusal said"):
            send_to_ps.process_jsonl_file(str(path), PROD)
    send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=elsewhere)
    assert [p["pano"]["pano_id"] for p in sent] == ["A", "B", "C"]


def test_hand_marks_with_nothing_left_to_send_still_reach_the_record(tmp_path, monkeypatch):
    """Mistake: writing the record only after a POST. A campaign that ends in a repeated pano,
    marked as the refusal says, stayed at 2 of 3 lines for good, and no band could follow."""
    path = _repeating(tmp_path, ["A", "B", "A"])
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=2, ignore_guard=True)
    with open(tmp_path / "results.jsonl.submitted", "a") as f:
        f.write("3\n")
    send_to_ps.process_jsonl_file(str(path), PROD, dry_run=True)
    assert _read_record(tmp_path)["endpoints"][PROD]["submitted_lines"] == 2
    record = _read_record(tmp_path)                 # an old campaign: the times must not move,
    record["endpoints"][PROD]["last_submission_utc"] = "2026-09-01T00:00:00Z"   # as nothing did
    (tmp_path / "results.jsonl.submission.json").write_text(json.dumps(record))
    send_to_ps.process_jsonl_file(str(path), PROD)
    state = _read_record(tmp_path)["endpoints"][PROD]
    assert len(sent) == 2 and state["submitted_lines"] == 3
    assert state["last_submission_utc"] == "2026-09-01T00:00:00Z"


def test_a_band_caught_up_with_its_sidecar_keeps_its_own_times(tmp_path, monkeypatch):
    """Mistake: stamping it with the endpoint's last send time (or now). live_positions orders
    campaigns by that time, so another one's positions would be taken for the live ones."""
    path, sent = _live_at_055(tmp_path, monkeypatch)
    go = dict(BAND, allow_band_old_server=True)
    record = _read_record(tmp_path)
    record["endpoints"][PROD]["last_submission_utc"] = "2026-09-01T00:00:00Z"
    (tmp_path / "results.jsonl.submission.json").write_text(json.dumps(record))
    send_to_ps.process_jsonl_file(str(path), PROD, **go)
    record = _read_record(tmp_path)
    state = record["endpoints"][PROD]
    assert state["last_submission_utc"] == state["bands"]["0.3-0.55"]["last_submission_utc"]
    state["last_submission_utc"] = "2026-09-01T00:00:00Z"
    state["min_confidence"] = 0.55
    state["bands"]["0.3-0.55"].update(submitted_lines=5, last_submission_utc="2026-10-15T00:00:00Z")
    (tmp_path / "results.jsonl.submission.json").write_text(json.dumps(record))
    del sent[:]
    send_to_ps.process_jsonl_file(str(path), PROD, **go)
    state = _read_record(tmp_path)["endpoints"][PROD]
    band = state["bands"]["0.3-0.55"]
    assert sent == [] and band["submitted_lines"] == 6
    assert (state["last_submission_utc"], band["last_submission_utc"]) == (
        "2026-09-01T00:00:00Z", "2026-10-15T00:00:00Z")


def test_a_complete_sidecar_with_nothing_to_send_claims_no_new_server(tmp_path, monkeypatch):
    """Mistake: a run that sends nothing crediting the sidecar's lines to whichever server it
    was pointed at, when no record says where they went."""
    path = _jsonl(tmp_path, 2)
    (tmp_path / "results.jsonl.submitted").write_text("1\n2\n")
    _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert not (tmp_path / "results.jsonl.submission.json").exists()


def test_a_band_with_repeats_can_start_beside_another_servers_band(tmp_path, monkeypatch):
    """Mistake: reading the lines added by hand as the other server's where this one holds
    nothing yet, and telling the person to move the sidecar aside, which undoes them."""
    path = _banded_jsonl(tmp_path, 2)
    path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
    sent = _capture_posts(monkeypatch)
    base, band = tmp_path / "results.jsonl.submitted", (
        tmp_path / "results.jsonl.band-0.3-0.55.submitted")
    for url in (TEST, PROD):
        send_to_ps.process_jsonl_file(str(path), url, min_confidence=0.55, ignore_guard=True)
        base.rename(tmp_path / f"base-{len(sent)}")
    go = dict(BAND, allow_band_old_server=True)
    send_to_ps.process_jsonl_file(str(path), TEST, ignore_guard=True, **go)
    band.rename(tmp_path / "band-test")
    del sent[:]
    with pytest.raises(ValueError, match=r"add .* 3 to .*band-0.3-0.55"):
        send_to_ps.process_jsonl_file(str(path), PROD, **go)
    band.write_text("3\n")
    with pytest.raises(ValueError, match="you added them by hand .*where it is .*pass "
                                         "--ignore-submission-guard on this one run.*raises "
                                         '"bands.0.3-0.55.submitted_lines" of'):
        send_to_ps.process_jsonl_file(str(path), PROD, **go)
    send_to_ps.process_jsonl_file(str(path), PROD, ignore_guard=True, **go)
    assert [p["pano"]["pano_id"] for p in sent] == ["PID1"]        # line 2 has nothing in the band
    state = _read_record(tmp_path)["endpoints"][PROD]["bands"]["0.3-0.55"]
    assert state["submitted_lines"] == 3


def test_repeats_that_were_all_sent_do_not_block_the_rest(tmp_path, monkeypatch):
    """Mistake: refusing over copies that are already live, which nothing can undo."""
    path = _repeating(tmp_path, ["A", "A", "B"])
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, limit=2, ignore_guard=True)
    send_to_ps.process_jsonl_file(str(path), PROD)
    assert [p["pano"]["pano_id"] for p in sent] == ["A", "A", "B"]


def test_an_append_that_repeats_itself_refuses(tmp_path, monkeypatch):
    """Mistake: append_check compares new lines with old ones only, never with each other."""
    path = _jsonl(tmp_path, 2)
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD)
    _append_records(path, ["PID3", "PID3"])
    with pytest.raises(ValueError, match=r"PID3 \(lines 3, 4\)"):
        send_to_ps.process_jsonl_file(str(path), PROD)
    assert len(sent) == 2


def test_a_band_over_a_repeated_pano_refuses(tmp_path, monkeypatch):
    """Mistake: sending the band labels of a repeated pano twice."""
    path = _banded_jsonl(tmp_path, 2)
    path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
    sent = _capture_posts(monkeypatch)
    send_to_ps.process_jsonl_file(str(path), PROD, min_confidence=0.55, ignore_guard=True)
    del sent[:]
    with pytest.raises(ValueError, match=r"add the line number\(s\) 3 to .*band-0.3-0.55"):
        send_to_ps.process_jsonl_file(str(path), PROD, allow_band_old_server=True, **BAND)
    assert sent == []
