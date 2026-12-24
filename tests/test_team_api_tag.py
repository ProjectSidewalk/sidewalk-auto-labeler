"""Issue #218: every /v3/api/ pull carries utm_source=team, which PS's admin API Analytics
page reads as our own traffic, and a User-Agent naming the script, which PS logs per call."""
import io
import json
import urllib.parse
import urllib.request

import pytest

import agree_rate as ar
import coverage_check as cc
import label_frame_beta as lfb
import provenance_gate as pg
import server_agree_check as sac


def _assert_tagged(path):
    u = urllib.parse.urlsplit(path)
    assert u.path.startswith('/v3/api/'), path
    assert urllib.parse.parse_qs(u.query).get('utm_source') == ['team'], path


def test_every_v3_api_path_is_tagged():
    paths = [ar.API_LABELS.format('CurbRamp'), ar.API_REGIONS, pg.API_LABELS,
             cc.API_RAW_LABELS.format(label_type='CurbRamp'), *sac.API.values()]
    for path in paths:
        _assert_tagged(path)


def test_eval_ps_clustering_paths_are_tagged():
    for mod in ('pandas', 'scipy', 'haversine'):
        pytest.importorskip(mod)
    import eval_ps_clustering as epc
    for path in (epc.api_labels('Crosswalk'), epc.api_clusters('Crosswalk'), epc.API_STREETS):
        _assert_tagged(path)


def test_pulls_send_the_scripts_user_agent(tmp_path, monkeypatch):
    for mod, name in ((ar, 'agree_rate'), (sac, 'server_agree_check'), (cc, 'coverage_check'),
                      (pg, 'provenance_gate'), (lfb, 'label_frame_beta')):
        assert mod.USER_AGENT.startswith(f'sidewalk-auto-labeler {name} (+https://'), name

    sent = []
    body = json.dumps({'type': 'FeatureCollection', 'features': [{}]}).encode()

    def urlopen(req, timeout):
        sent.append(req.get_header('User-agent'))
        return io.BytesIO(body)
    monkeypatch.setattr(urllib.request, 'urlopen', urlopen)
    ar.fetch('https://ps.example.org' + sac.API['streets'], tmp_path / 's.geojson',
             user_agent=sac.USER_AGENT)

    class Response:
        status_code, content = 200, body

    def get(url, timeout, headers):
        sent.append(headers['User-Agent'])
        return Response()
    monkeypatch.setattr(cc.requests, 'get', get)
    cc.fetch_json('https://ps.example.org' + cc.API_RAW_LABELS.format(label_type='CurbRamp'))
    assert sent == [sac.USER_AGENT, cc.USER_AGENT]
