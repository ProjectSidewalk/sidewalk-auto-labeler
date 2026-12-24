"""send_to_ps asks the server which panos already hold live AI labels before the first POST.

FakePS stands in for both HTTP calls. By default it is an OLD server, which inserts whatever it
is sent (Vancouver, WA, 2025: 1,357 labels live twice), so a duplicate the check misses shows up
as one. Nothing touches the network.
"""
import json
from types import SimpleNamespace

import pytest
import requests

import send_to_ps
from conftest import REAL_LIVE_AI_LABELS

URL = "https://ps.example/ai/submitLabelsOnPano"
CURB, FAR = "CurbRamp", "Crosswalk"


class FakePS:
    def __init__(self):
        self.labels, self.gets, self.posts, self.die_after = [], [], 0, None

    def get(self, url, **kwargs):
        self.gets.append((url, kwargs))
        return self.answer(json.dumps(self.export()).encode())

    def export(self):
        return {"type": "FeatureCollection", "features": [
            {"type": "Feature", "geometry": None,
             "properties": {"pano_id": p, "label_type": t, "label_source": s}}
            for p, t, s in self.labels]}

    @staticmethod
    def answer(content, status=200):
        r = requests.Response()
        r.status_code, r._content = status, content
        return r

    def post(self, payload, url, key=None):
        self.posts += 1
        self.labels += [(payload["pano"]["pano_id"], payload.get("label_type") or CURB, "ai")
                        for _ in payload["labels"]]
        if self.posts == self.die_after:
            raise KeyboardInterrupt      # saved, and killed before the sidecar line
        return SimpleNamespace(status_code=200)


@pytest.fixture
def ps(monkeypatch):
    server = FakePS()
    monkeypatch.setattr(send_to_ps, "live_ai_labels", REAL_LIVE_AI_LABELS)
    monkeypatch.setattr(requests, "get", server.get)
    monkeypatch.setattr(send_to_ps, "send_to_project_sidewalk", server.post)
    return server


def _file(tmp_path, confidences, name="results.jsonl", y=0.6):
    """One pano per confidence, one CurbRamp detection each."""
    path = tmp_path / name
    path.write_text("".join(json.dumps({
        "detections": [{"x_normalized": 0.5, "y_normalized": y, "confidence": c}],
        "label_type": CURB, "model_id": "rampnet-model",
        "pano": {"panorama_id": f"P{i}", "width": 16384, "height": 8192}}) + "\n"
        for i, c in enumerate(confidences, 1)))
    return path


def _two_types(tmp_path, n, crosswalk_y=0.7):
    model = {"model_id": "m", "model_training_date": "10-01-2026", "api_version": "1.0.0",
             "model_repo": "r", "model_revision": "s"}
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps({
        "detections": [
            {"label_type": CURB, "x_normalized": 0.5, "y_normalized": 0.6, "confidence": 0.9},
            {"label_type": FAR, "x_normalized": 0.5, "y_normalized": crosswalk_y,
             "confidence": 0.9}],
        "label_type": None, "label_types": [FAR, CURB], "models": {CURB: model, FAR: model},
        "pano": {"panorama_id": f"P{i}", "width": 16384, "height": 8192}}) + "\n"
        for i in range(1, n + 1)))
    return path


def _send(path, **kwargs):
    send_to_ps.process_jsonl_file(str(path), URL, **kwargs)


def _sidecar(path):
    return path.with_name(path.name + ".submitted")


def test_a_restarted_send_is_refused_before_any_post(tmp_path, ps):
    """Vancouver: interrupted, then started again with nothing remembering the first part. The
    guards on our own files see a first send, and --ignore-submission-guard does not help."""
    path = _file(tmp_path, [0.9] * 5)
    _send(path, limit=2)
    _sidecar(path).unlink()
    send_to_ps.submission_record_path(str(path)).unlink()
    before = list(ps.labels)
    for ignore_guard in (False, True):
        with pytest.raises(ValueError, match=r"2 line\(s\).*CurbRamp: 1, 2 .*results\.jsonl\.submitted"):
            _send(path, ignore_guard=ignore_guard)
    assert (ps.posts, ps.labels) == (2, before)
    assert not _sidecar(path).exists()


def test_a_resume_with_the_right_sidecar_goes_through(tmp_path, ps):
    path = _file(tmp_path, [0.9] * 5)
    for limit in (2, 1, None):
        _send(path, limit=limit)
    assert sorted(ps.labels) == [(f"P{i}", CURB, "ai") for i in range(1, 6)]


def test_one_line_missing_from_the_sidecar_is_named_and_adding_it_repairs_the_resume(tmp_path, ps):
    """A line saved by the server when the run was killed: refused, and fixed by hand."""
    path = _file(tmp_path, [0.9] * 5)
    ps.die_after = 3
    with pytest.raises(SystemExit):
        _send(path)
    with pytest.raises(ValueError, match=r"1 line\(s\).*CurbRamp: 3 "):
        _send(path)
    assert ps.posts == 3
    with open(_sidecar(path), "a") as f:
        f.write("3\n")
    _send(path)
    assert sorted(ps.labels) == [(f"P{i}", CURB, "ai") for i in range(1, 6)]


def test_only_live_ai_labels_of_the_type_about_to_be_sent_count(tmp_path, ps):
    path = _file(tmp_path, [0.9, 0.9, 0.2])
    ps.labels = [("P1", CURB, "human"), ("P2", FAR, "ai"),
                 ("P3", CURB, "ai")]         # this line sends no label, so it adds none
    _send(path)
    assert ps.posts == 3


def test_the_whole_file_is_checked_whatever_the_limit(tmp_path, ps):
    ps.labels = [("P5", CURB, "ai")]
    with pytest.raises(ValueError, match="CurbRamp: 5 "):
        _send(_file(tmp_path, [0.9] * 5), limit=1)
    assert ps.posts == 0


def test_each_type_is_checked_against_its_own_sidecar(tmp_path, ps):
    path = _two_types(tmp_path, 2)
    _send(path, no_crosswalk_gate=True, limit=1)
    assert ps.gets[0][1]["params"]["labelType"] == "Crosswalk,CurbRamp"
    _send(path, no_crosswalk_gate=True)      # the right sidecars: nothing is refused
    assert ps.posts == 4
    send_to_ps.type_sidecar_path(str(path), FAR).write_text("1\n")
    with pytest.raises(ValueError, match=r"Crosswalk: 2 \(results\.jsonl\.type-Crosswalk\.submitted\)"):
        _send(path, no_crosswalk_gate=True, ignore_guard=True)
    assert ps.posts == 4


def test_a_label_the_range_gate_holds_back_is_not_about_to_be_sent(tmp_path, ps):
    ps.labels = [("P1", FAR, "ai")]
    _send(_two_types(tmp_path, 1, crosswalk_y=0.51), no_crosswalk_gate=True)
    assert ps.posts == 2


def test_a_label_the_send_gate_drops_is_not_about_to_be_sent(tmp_path, ps):
    path = _two_types(tmp_path, 1)
    campaigns = {FAR: (set(), 0.23, send_to_ps.type_sidecar_path(str(path), FAR))}
    ps.labels = [("P1", FAR, "ai")]
    for keep in (False, True):
        gate = SimpleNamespace(keeps=lambda *a: keep)
        check = lambda: send_to_ps.check_not_already_live(path, URL, campaigns, {FAR: None},
                                                          {FAR: gate})
        if keep:
            with pytest.raises(ValueError, match="Crosswalk: 1 "):
                check()
        else:
            check()


WHOLE = json.dumps({"type": "FeatureCollection", "features": [
    {"properties": {"pano_id": "ELSEWHERE", "label_type": CURB, "label_source": "ai"}}]})


def _raise(error):
    raise error


@pytest.mark.parametrize("answer", [
    lambda: _raise(requests.exceptions.ReadTimeout("slow")),
    lambda: _raise(requests.exceptions.ConnectionError("refused")),
    lambda: _raise(requests.exceptions.ChunkedEncodingError("cut off")),
    lambda: FakePS.answer(WHOLE.encode(), 503),
    lambda: FakePS.answer(b""),
    lambda: FakePS.answer(WHOLE[:-2].encode()),                      # 200, then cut off
    lambda: FakePS.answer(b"<html>down</html>"),
    lambda: FakePS.answer(b'{"status": "Error", "features": []}'),
    lambda: FakePS.answer(b"[]"),
    lambda: FakePS.answer(b'{"type": "FeatureCollection", "features": null}'),
    lambda: FakePS.answer(WHOLE.replace("label_source", "x").encode()),   # before v11.23.0
    lambda: FakePS.answer(WHOLE.replace('"ELSEWHERE"', "null").encode()),
], ids=["timeout", "no-connection", "dropped", "503", "empty", "cut", "html", "error-json", "list",
        "null-features", "no-label-source", "null-pano"])
def test_a_server_that_cannot_answer_refuses_the_send(tmp_path, ps, monkeypatch, answer):
    path = _file(tmp_path, [0.9])
    monkeypatch.setattr(requests, "get", lambda *a, **k: answer())
    with pytest.raises(ValueError, match=r"could not say which panos.*--no-live-check"):
        _send(path)
    assert ps.posts == 0
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakePS.answer(WHOLE.encode()))
    _send(path)                              # the control: the same body, whole
    assert ps.posts == 1


def test_who_is_asked_and_how(tmp_path, ps):
    _send(_file(tmp_path, [0.9]), api_key="SECRET")
    (url, kwargs), = ps.gets
    assert url == "https://ps.example/v3/api/rawLabels"
    assert kwargs["params"] == {"labelSource": "ai", "labelType": CURB, "filetype": "geojson",
                                "utm_source": "team"}
    assert "send_to_ps" in kwargs["headers"]["User-Agent"]
    assert "SECRET" not in repr(kwargs) and kwargs["timeout"]


def test_runs_that_send_no_label_ask_nobody(tmp_path, ps):
    path = _file(tmp_path, [0.9, 0.9])
    _send(path, dry_run=True)
    assert (ps.gets, ps.posts) == ([], 0)
    _send(path)
    _send(path)                              # everything is in the sidecar
    assert (len(ps.gets), ps.posts) == (1, 2)


def test_a_band_is_not_checked(tmp_path, ps):
    """It adds to panos that hold labels, and its servers are too old to answer."""
    path = _file(tmp_path, [0.9, 0.4])
    _send(path, min_confidence=0.55)
    _send(path, min_confidence=0.3, max_confidence=0.55, allow_band_old_server=True)
    assert len(ps.gets) == 1
    assert ps.posts == 3


def test_the_override_asks_nobody_and_is_recorded(tmp_path, ps, monkeypatch):
    path = _file(tmp_path, [0.9])
    ps.labels = [("P1", CURB, "ai")]
    monkeypatch.setattr("sys.argv", ["send_to_ps.py", str(path), "--endpoint", URL,
                                     "--no-live-check"])
    send_to_ps.main()
    assert (ps.gets, ps.posts) == ([], 1)
    record = json.loads(send_to_ps.submission_record_path(str(path)).read_text())
    assert record["endpoints"][URL]["live_check"]["overridden"] is True
