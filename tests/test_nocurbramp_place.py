"""Rule D2 (#169): curb_placement.py and scripts/nocurbramp_place.py on drawn streets whose curb is
known, then build -> draw -> place -> export -> send_to_ps with the POST stubbed. CPU only, no
network, no torch: the panoramas are painted one grey per class and the segmenter reads it back."""
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import corner_inventory as ci
import corner_labels as cl
import curb_placement as cp
import footway_segmentation as fs
import geo
import nocurbramp_place as npl
import presend_guards
import send_to_ps
import sent_corners
from conftest import real_folder_of_sent_corners
from test_corner_labels import at, block, corner, unit

CENTRE = {'lat': at(0, 0)[0], 'lng': at(0, 0)[1]}
NE = {'start_deg': 0.0, 'width_deg': 90.0}
LABEL = at(6.5, 6.5)                 # the map's label point, on the bisector of the NE corner
URL = 'https://ps.example/ai/submitLabelsOnPano'
OTHER_URL = 'https://ps-test.example/ai/submitLabelsOnPano'


def street(e, n, curb=5.0, corner_curb=cp.CURB, walk=True):
    """Grid codes at (e, n): two crossing streets, half-width `curb`, a 0.3 m curb, a 2 m walk."""
    out = np.minimum(np.abs(e), np.abs(n)) - curb      # metres behind the curb's face
    codes = np.full(np.shape(e), cp.OTHER_GROUND)
    if walk:
        codes[out < 2.3] = cp.WALK
    codes[out < 0.3] = corner_curb
    codes[out < 0] = cp.ROAD
    return codes


def pano_codes(pano, x, y, world):
    """Grid codes of `world` along the pano's rays; UNSEEN above the horizon or past 60 m."""
    e0, n0 = geo.LocalFrame(CENTRE['lat'], CENTRE['lng']).to_enu(pano['lat'], pano['lng'])
    dip = np.maximum((np.asarray(y) - 0.5) * math.pi, 1e-6)
    rng, az = cp.CAMERA_HEIGHT_M / np.tan(dip), np.radians(pano['heading'] + (x - 0.5) * 360.0)
    codes = world(e0 + rng * np.sin(az), n0 + rng * np.cos(az))
    return np.where(rng < 60.0, codes, cp.UNSEEN)


def camera(heading, e=0.0, n=0.0):
    lat, lng = at(e, n)
    return {'lat': lat, 'lng': lng, 'heading': heading}


def view(pano, world, towards=at(8.5, 8.5)):
    x = npl.view_centre(pano, *towards)
    px, py = fs.tile_pixel_to_equirect(cp.view_heading_deg(x), cp.VIEW_PITCH_DEG, cp.VIEW_PX,
                                       cp.VIEW_FOV_DEG)
    return cp.View(pano, x, pano_codes(pano, px, py, world))


def place(*views, label=LABEL, sector=NE):
    return cp.place(views, *label, CENTRE, sector)


def ground(lat, lng):
    return geo.LocalFrame(CENTRE['lat'], CENTRE['lng']).to_enu(lat, lng)


# ----------------------------------------------------------------- where the label lands

@pytest.mark.parametrize('heading', [0.0, 45.0, 137.0, 225.0, 226.5, 300.0])
@pytest.mark.parametrize('e, n', [(0.0, 0.0), (-3.0, 2.0), (2.0, -4.0)])
def test_the_label_lands_on_the_curb_from_any_camera(heading, e, n):
    """The view is pitched 25 degrees down. At heading 225 the corner is behind the car, so its
    view and the ground grid cross the panorama's seam; the dot must not move."""
    pano = camera(heading, e, n)
    spot, why = place(view(pano, street))
    assert why is None
    ge, gn = ground(spot.lat, spot.lng)
    behind_face = min(ge, gn) - 5.0
    assert 0.0 <= behind_face <= 0.6         # from the curb's face to 0.3 m behind the curb
    # The pixel is that ground point, for the projection every label of this rule uses.
    back = cl.project(pano, spot.lat, spot.lng)
    assert (back.x_norm - spot.x + 0.5) % 1.0 - 0.5 == pytest.approx(0, abs=1e-5)
    assert back.y_norm == pytest.approx(spot.y, abs=1e-5)
    assert 0.0 <= spot.x < 1.0 and spot.moved_m <= cp.MAX_MOVE_M


def test_the_seam_case_really_crosses_the_seam():
    _, x, _ = cp.ground_grid(view(camera(225.0), street), *LABEL)
    assert x.min() < 0.01 and x.max() > 0.99


def test_a_nearer_driveway_cut_loses_to_a_full_curb_and_never_carries_a_label():
    def cut_near_the_corner(e, n):
        codes = street(e, n)
        codes[(codes == cp.CURB) & (np.hypot(e - 5, n - 5) < 3.0)] = cp.CUT
        return codes
    pano = camera(0.0)
    spot, _ = place(view(pano, cut_near_the_corner))
    ge, gn = ground(spot.lat, spot.lng)
    assert math.hypot(ge - 5, gn - 5) > 2.5 and 0.0 <= min(ge, gn) - 5.0 <= 0.6
    assert place(view(pano, lambda e, n: street(e, n, corner_curb=cp.CUT))) == (None, 'no_full_curb')


def test_a_corner_without_a_curb_gets_no_label():
    pano = camera(0.0)
    for nothing in (cp.OTHER_GROUND, cp.WALK):
        assert place(view(pano, lambda e, n: street(e, n, corner_curb=nothing))) == (
            None, 'no_full_curb')
    grass = view(pano, lambda e, n: np.full(np.shape(e), cp.OTHER_GROUND))
    assert place(grass) == (None, 'no_usable_view')
    assert place() == (None, 'no_usable_view')


def test_a_curb_too_far_from_the_label_point_is_not_this_corners():
    pano = camera(0.0)
    assert place(view(pano, lambda e, n: street(e, n, curb=1.5)), label=at(9, 9)) == (
        None, 'no_usable_view')
    spot, _ = place(view(pano, lambda e, n: street(e, n, curb=3.5)), label=at(9, 9))
    assert spot.moved_m == pytest.approx(5.5, abs=0.4)


def test_a_thin_median_is_not_the_edge():
    def with_median(e, n):
        codes = street(e, n)
        codes[(np.abs(e - 2.0) < 0.4) & (n > 0)] = cp.CURB
        return codes
    spot, _ = place(view(camera(0.0), with_median), label=at(3.0, 9.0))
    assert ground(spot.lat, spot.lng)[0] >= 5.0


def test_a_hidden_curb_goes_to_the_next_view_which_is_read_only_then():
    van = lambda e, n: np.where(np.hypot(e - 5.5, n - 5.5) < 4.0, cp.UNSEEN, street(e, n))  # noqa: E731
    clear, hidden = view(camera(0.0), street), view(camera(0.0), van)
    assert place(hidden) == (None, 'no_usable_view')
    spot, _ = place(hidden, clear)
    assert spot.view == 1

    def views():
        yield clear
        raise AssertionError('a second view was segmented for nothing')
    assert cp.place(views(), *LABEL, CENTRE, NE)[0].view == 0


def test_the_first_usable_view_decides():
    """A clear driveway cut in the first view is an answer: a later view does not overrule it."""
    cut = view(camera(0.0), lambda e, n: street(e, n, corner_curb=cp.CUT))
    assert place(cut, view(camera(0.0), street)) == (None, 'no_full_curb')


def test_the_sidewalk_screen(monkeypatch):
    pano = camera(0.0)
    assert place(view(pano, lambda e, n: street(e, n, walk=False))) == (None, 'no_sidewalk_seen')
    v = view(pano, street)
    seen = round(cp.walk_area_m2(cp.ground_grid(v, *LABEL)[0]), 2)
    assert seen > cp.MIN_WALK_M2
    monkeypatch.setattr(cp, 'MIN_WALK_M2', seen)
    assert place(v)[0].walk_m2 == seen
    monkeypatch.setattr(cp, 'MIN_WALK_M2', seen + 0.01)
    assert place(v) == (None, 'no_sidewalk_seen')


def test_a_label_never_leaves_its_corners_sector():
    v = view(camera(0.0), street)
    assert place(v, sector={'start_deg': 300.0, 'width_deg': 110.0})[0]      # through north
    assert place(v, sector={'start_deg': 90.0, 'width_deg': 90.0}) == (None, 'off_sector')
    assert place(v, sector={'start_deg': 270.0, 'width_deg': 90.0}) == (None, 'off_sector')


def test_ground_past_25_m_is_not_read():
    v = view(camera(0.0, 0.0, -14.0), street)
    codes, _, _ = cp.ground_grid(v, *LABEL)
    k = int(round(cp.HALF_M / cp.CELL_M))
    ax = np.arange(-k, k + 1) * cp.CELL_M
    rng = np.hypot(6.5 + ax[None, :], 20.5 - ax[:, None])
    assert (codes[rng > 25.1] == cp.UNSEEN).all() and (codes[rng < 24.9] != cp.UNSEEN).all()


def test_the_view_reaches_the_ground_beside_the_car():
    """Pitched 25 degrees down it sees from 0.9 m out; a level view would start at 2.5 m."""
    codes, _, _ = cp.ground_grid(view(camera(0.0), street, towards=at(0, 8.5)), *at(0, 6.0))
    row = int(round((cp.HALF_M + 6.0 - 1.5) / cp.CELL_M))         # 1.5 m ahead of the camera
    assert codes[row, codes.shape[1] // 2] == cp.ROAD


def test_a_car_park_without_a_curb_is_not_the_street():
    """The larger patch of road is a car park on the lawn; the street is the one with the curb."""
    g = np.full((161, 161), cp.OTHER_GROUND)
    g[:75], g[130:], g[127:130] = cp.ROAD, cp.ROAD, cp.CURB
    s = cp.snap_edge(g)
    assert s['edge'] == 'curb' and 127 <= s['row'] < 130


def test_a_corner_at_the_edge_of_the_range_still_has_a_view():
    """The build accepts a panorama 25 m away, then rounds the corner to 6 decimals, which can put
    it a few centimetres past 25 m. The view centre must still be found, and be the same number."""
    cam, past = camera(30.0), 0
    for k in range(400):
        a = k * 0.37
        lat, lng = at(24.999 * math.sin(a), 24.999 * math.cos(a))
        assert cl.candidate_views(lat, lng, ['p'], {'p': cam})[0]
        lat, lng = cl.r6(lat), cl.r6(lng)
        x, proj = npl.view_centre(cam, lat, lng), cl.project(cam, lat, lng)
        past += proj is None
        assert x == pytest.approx((0.5 + (math.degrees(a) - 30.0) / 360.0) % 1.0, abs=5e-4)
        assert proj is None or x == round(proj.x_norm % 1.0, 6)
    assert past


def test_a_renamed_segmenter_class_is_refused():
    names = dict(enumerate(cp.CLASS_CODES))
    cp.code_table(names)
    with pytest.raises(ValueError, match='Curb Cut'):
        cp.code_table({i: n for i, n in names.items() if n != 'Curb Cut'})


# ------------------------------------------------------------------- build to send, on files

IDS = {cp.UNSEEN: 'Car', cp.ROAD: 'Road', cp.CURB: 'Curb', cp.CUT: 'Curb Cut', cp.WALK: 'Sidewalk',
       cp.OTHER_GROUND: 'Terrain'}
NAMES = {**IDS, **{10 + i: n for i, n in enumerate(sorted(set(cp.CLASS_CODES) - set(IDS.values())))}}


class GreyReader:
    """A segmenter for painted panoramas: grey 40 * code -> class id `code`."""
    id2label, calls = NAMES, 0

    def __call__(self, image):
        GreyReader.calls += 1
        return np.rint(image[..., 0] / 40.0).astype(np.uint8)


def paint(path, pano, world):
    w = 2048
    x, y = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(w // 2) + 0.5) / (w // 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((pano_codes(pano, x, y, world) * 40).astype(np.uint8)).save(path, quality=95)


@pytest.fixture
def city(tmp_path, monkeypatch):
    """Three intersections 1 km apart (a, b, c), two missing-ramp corners at a and one at b and c.
    Panos Pa0, Pa1 (older), Pb0, Pc0. b's only pano shows no curb."""
    monkeypatch.setattr(npl, 'SOURCE_W', 2048)
    monkeypatch.setattr(cl, 'tool_version', lambda: {'file': 'x', 'git_sha': 'b' * 40, 'dirty': False})
    monkeypatch.setattr(sent_corners, 'git_keeps', lambda path: True)
    GreyReader.calls = 0
    run, store, records, units = tmp_path / 'run', tmp_path / 'store', [], []
    for k, (name, heading) in enumerate((('a', 225.0), ('b', 0.0), ('c', 90.0))):
        lat0, lng0 = at(1000.0 * k, 0)
        frame = geo.LocalFrame(lat0, lng0)
        pids = [f'P{name}0', f'P{name}1'] if name == 'a' else [f'P{name}0']
        for i, pid in enumerate(pids):
            lat, lng = frame.to_latlng(-1.0 * i, 0.0)
            pano = {'lat': lat, 'lng': lng, 'heading': heading}
            b = dict(block(pid, heading=heading), lat=lat, lng=lng,
                     capture_date=('2023-05', '2014-01')[i])
            records.append({'detections': [], 'label_type': 'CurbRamp', 'pano': b})
            world = ((lambda e, n: np.full(np.shape(e), cp.OTHER_GROUND)) if name == 'b' else street)
            # `street` is drawn about CENTRE; paint in this unit's own frame
            local = camera(heading, -1.0 * i, 0.0)
            paint(store / pid[:2] / f'{pid}.jpg', local, world)
        corners = []
        for c in range(2 if name == 'a' else 1):
            q = math.radians(90.0 * c + 45.0)
            d = corner(c, 0, 0, panos=pids)
            d['lat'], d['lng'] = frame.to_latlng(12 * math.sin(q), 12 * math.cos(q))
            d.update(start_deg=90.0 * c, width_deg=90.0, site_ids=[7])
            corners.append(d)
        units.append(unit(corners, name=f'city:res:{name}', lat=lat0, lng=lng0))
    ci.write_jsonl_lf(run / 'results.jsonl', records)
    # One fused site, 9.6 m from every unit it is assigned to would need one each: give each its own.
    sites = []
    for k, u in enumerate(units):
        s = geo.LocalFrame(u['lat'], u['lng']).to_latlng(9.6, 0)
        sites.append({'site_id': 100 + k, 'lat': s[0], 'lng': s[1], 'n_operational': 1,
                      'members': [{'pano_id': 'Pa0', 'confidence': 0.9}]})
        for c in u['corners']:
            c['site_ids'] = [100 + k]
    ci.write_jsonl_lf(run / 'sites.jsonl', sites)
    (run / 'sites_meta.json').write_text(json.dumps({'params': {'min_confidence': 0.3}}))
    ci.write_jsonl_lf(tmp_path / 'corners_full.jsonl', units)
    return build_in(SimpleNamespace(store=store, work=tmp_path / 'work', tmp=tmp_path), 'build')


def build_in(city, name):
    """The city with a build folder of its own, made from its corner table as it is now."""
    build = city.tmp / name
    cl.main(['build', '--city', 'testcity', '--na-read', 'discount', '--corners',
             str(city.tmp / 'corners_full.jsonl'), '--run-dir', str(city.tmp / 'run'), '--out', str(build)])
    return SimpleNamespace(**{**vars(city), 'build': build})


def run_place(city, *extra, segmenter=GreyReader):
    a = SimpleNamespace(dir=str(city.build), panos=str(city.store), work=str(city.work), order=None,
                        labels=None, skip_missing=False, device='cpu', download_model=False,
                        allow_dirty=False)
    for k, v in extra:
        setattr(a, k, v)
    npl.cmd_place(a, segmenter=segmenter)
    return (ci.read_jsonl(city.build / 'proposals.placed.jsonl'),
            json.loads((city.build / 'proposals.placed.json').read_text()),
            {r['key']: r['reason'] for r in csv.DictReader(open(city.build / 'unplaced.csv'))})


def export(city, name='results.jsonl', say=('--nothing-sent',), url=URL):
    """Export the placed proposals; `say` is what the caller claims about earlier sends."""
    out = city.tmp / name
    cl.main(['export', '--dir', str(city.build), '--proposals',
             str(city.build / 'proposals.placed.jsonl'), '--out', str(out), '--endpoint', url,
             *map(str, say)])
    return out


def own_ground(p):
    """Metres east and north of its own intersection of the pixel a placed proposal records."""
    k = 'abc'.index(p['unit'][-1])
    lat, lng = cp.ground_point({'lat': p['pano']['lat'], 'lng': p['pano']['lng'],
                                'heading': p['pano']['heading_deg']},
                               p['x_normalized'], p['y_normalized'])
    return geo.LocalFrame(*at(1000.0 * k, 0)).to_enu(lat, lng)


def fake_post(monkeypatch):
    sent, ok = [], SimpleNamespace(status_code=200, ok=True, text='')
    monkeypatch.setattr(send_to_ps, 'send_to_project_sidewalk',
                        lambda payload, url, key=None: sent.append(payload) or ok)
    return sent


def test_from_panorama_files_to_sent_labels(city, monkeypatch):
    # Placed by a later commit than the one that built the proposals: the labels name this one.
    monkeypatch.setattr(cl, 'tool_version', lambda: {'file': 'x', 'git_sha': 'c' * 40, 'dirty': False})
    placed, rec, reasons = run_place(city)
    assert [p['key'] for p in placed] == ['city:res:a#0', 'city:res:a#1', 'city:res:c#0']
    assert reasons == {'city:res:b#0': 'no_usable_view'} and rec['labels_by_view'] == {'1': 3}
    before = {p['key']: p for p in ci.read_jsonl(city.build / 'proposals.jsonl')}
    for p in placed:
        assert (p['x_normalized'], p['y_normalized']) != (
            before[p['key']]['x_normalized'], before[p['key']]['y_normalized'])
        assert p['label_point'] == before[p['key']]['label_point']
        # The recorded PIXEL, cast back to the ground, is on this corner's curb, straight across
        # from the label point (8.8 m out on the bisector, so 6.2 m from both centre lines).
        ge, gn = own_ground(p)
        sign = 1 if p['corner'] == 0 else -1
        assert 5.0 <= min(ge, sign * gn) <= 5.6
        assert math.hypot(ge - 6.22, sign * gn - 6.22) < 1.4

    out = export(city)
    lines = ci.read_jsonl(out)
    assert [(x['pano']['panorama_id'], len(x['detections'])) for x in lines] == [('Pa0', 2), ('Pc0', 1)]
    assert lines[0]['models']['NoCurbRamp']['model_id'] == 'corner-rule@' + 'c' * 12
    assert lines[0]['models']['NoCurbRamp']['model_revision'] == 'c' * 40
    assert lines[0]['models']['NoCurbRamp']['model_training_date'] == '12-23-2026'

    sent = fake_post(monkeypatch)
    before = sorted(p.name for p in city.tmp.iterdir())
    assert presend_guards.ask_guards(out, URL) == ('would send', '')
    assert sent == [] and sorted(p.name for p in city.tmp.iterdir()) == before
    send_to_ps.process_jsonl_file(str(out), URL, dry_run=True)
    assert sent == []
    send_to_ps.process_jsonl_file(str(out), URL)
    assert [(s['label_type'], s['pano']['pano_id'], len(s['labels'])) for s in sent] == [
        ('NoCurbRamp', 'Pa0', 2), ('NoCurbRamp', 'Pc0', 1)]
    # What the server gets is the placed pixel, on the pano's own size.
    for s in sent:
        want = [(round(p['x_normalized'] * p['pano']['width']) % p['pano']['width'],
                 round(p['y_normalized'] * p['pano']['height']))
                for p in placed if p['pano']['pano_id'] == s['pano']['pano_id']]
        assert [(q['pano_x'], q['pano_y']) for q in s['labels']] == want


def test_a_pilot_is_never_sent_twice(city, monkeypatch):
    run_place(city)
    out = export(city)
    sent = fake_post(monkeypatch)
    send_to_ps.process_jsonl_file(str(out), URL, limit=1)
    send_to_ps.process_jsonl_file(str(out), URL)              # resumes with the second line
    send_to_ps.process_jsonl_file(str(out), URL)              # nothing left
    assert [s['pano']['pano_id'] for s in sent] == ['Pa0', 'Pc0']
    assert presend_guards.ask_guards(out, URL)[0] == 'nothing left to send'
    # The same file rebuilt with other labels, under the same name: refused, not resent.
    out.write_text(out.read_text().replace('"rank": 1', '"rank": 9'))
    with pytest.raises(ValueError):
        send_to_ps.process_jsonl_file(str(out), URL)
    assert len(sent) == 2
    assert presend_guards.ask_guards(out, URL)[0] == 'refused'
    # A lost sidecar beside a finished record is refused too.
    out.write_text(out.read_text().replace('"rank": 9', '"rank": 1'))
    (city.tmp / 'results.jsonl.submitted').unlink()
    with pytest.raises(ValueError):
        send_to_ps.process_jsonl_file(str(out), URL)
    assert len(sent) == 2


def test_the_guard_tool_writes_nothing_when_only_the_record_is_behind(city, monkeypatch):
    """Lines marked by hand: a real run sends nothing and brings the record up to date."""
    run_place(city)
    out = export(city)
    fake_post(monkeypatch)
    send_to_ps.process_jsonl_file(str(out), URL, limit=1)
    with open(city.tmp / 'results.jsonl.submitted', 'a') as f:
        f.write('2\n')
    before = {p.name: p.read_bytes() for p in city.tmp.iterdir() if p.is_file()}
    assert presend_guards.ask_guards(out, URL) == ('nothing left to send', '')
    assert {p.name: p.read_bytes() for p in city.tmp.iterdir() if p.is_file()} == before


def test_the_guard_tool_asks_about_the_key_and_the_file(city, monkeypatch, capsys):
    run_place(city)
    out, plain = export(city), URL.replace('https', 'http')
    monkeypatch.delenv('PS_INTERNAL_API_KEY', raising=False)
    assert presend_guards.main([str(out), '--endpoint', plain]) == 0
    monkeypatch.setenv('PS_INTERNAL_API_KEY', 'not-a-real-key')
    assert presend_guards.main([str(out), '--endpoint', URL]) == 0
    assert presend_guards.main([str(out), '--endpoint', plain]) == 1
    said = capsys.readouterr().out
    assert 'REFUSED: Refusing to send the API key' in said and 'not-a-real-key' not in said
    monkeypatch.setenv('OTHER_KEY', 'x')
    monkeypatch.delenv('PS_INTERNAL_API_KEY')
    assert presend_guards.main([str(out), '--endpoint', plain, '--api-key-env', 'OTHER_KEY']) == 1
    with pytest.raises(SystemExit) as e:
        presend_guards.main([str(city.tmp / 'nothing.jsonl'), '--endpoint', URL])
    assert e.value.code == 2 and 'does not exist' in capsys.readouterr().err


def test_the_draw_leaves_out_used_corners_and_sent_panos(city):
    units, panos, out = city.tmp / 'units.txt', city.tmp / 'panos.txt', city.tmp / 'order.csv'
    units.write_text('# rated\ncity:res:b  # by Jon\n\n')
    panos.write_text('Pc0\n')

    def drawn(*extra):
        npl.main(['draw', '--dir', str(city.build), '--out', str(out), *extra])
        return [r['key'] for r in csv.DictReader(open(out))]
    everything = drawn()
    assert len(everything) == 3 and len({k.split('#')[0] for k in everything}) == 3
    assert everything == drawn() and {tuple(drawn('--seed', str(s))) for s in range(8)} != {
        tuple(everything)}
    left = drawn('--exclude-units', str(units), '--exclude-panos', str(panos))
    assert [k.split('#')[0] for k in left] == ['city:res:a']
    # A pilot without downloads: c's panorama is not on disk, so c is not drawn.
    (city.store / 'Pc' / 'Pc0.jpg').unlink()
    assert {k.split('#')[0] for k in drawn('--on-disk', str(city.store))} == {
        'city:res:a', 'city:res:b'}
    # Pa1 could only carry a's label if Pa0 were unusable; one label on it is already too many.
    panos.write_text('Pa1\n')
    assert 'city:res:a' not in {k.split('#')[0] for k in drawn('--exclude-panos', str(panos))}


def test_the_order_and_the_label_count_are_kept(city):
    order = city.tmp / 'order.csv'
    order.write_text('order,key\n1,city:res:c#0\n2,city:res:b#0\n3,city:res:a#1\n')
    placed, rec, reasons = run_place(city, ('order', str(order)))
    assert [(p['key'], p['rank']) for p in placed] == [('city:res:c#0', 1), ('city:res:a#1', 3)]
    assert [x['pano']['panorama_id'] for x in ci.read_jsonl(export(city))] == ['Pc0', 'Pa0']
    placed, rec, reasons = run_place(city, ('order', str(order)), ('labels', 1))
    assert len(placed) == 1 and rec['corners_tried'] == 1 and reasons == {}
    order.write_text('order,key\n1,city:res:c#0\n2,city:res:c#0\n')
    with pytest.raises(SystemExit, match='repeated'):
        run_place(city, ('order', str(order)))


def test_missing_and_broken_panoramas_stop_the_run_and_are_listed(city):
    (city.store / 'Pc' / 'Pc0.jpg').unlink()
    a0 = city.store / 'Pa' / 'Pa0.jpg'
    whole = a0.read_bytes()
    a0.write_bytes(whole[:len(whole) // 2])
    with pytest.raises(SystemExit, match='panos_needed'):
        run_place(city)
    need = (city.work / 'panos_needed.txt').read_text().split()
    assert 'Pc/Pc0.jpg' in need and 'Pa/Pa0.jpg' in need and 'Pa/Pa1.jpg' not in need
    assert not (city.build / 'proposals.placed.jsonl').exists()
    with pytest.raises(SystemExit, match='no corner got a label'):
        run_place(city, ('skip_missing', True))
    a0.write_bytes(whole)
    placed, rec, reasons = run_place(city, ('skip_missing', True))
    assert reasons['city:res:c#0'] == 'pano_not_in_store' and rec['corners_skipped_no_pano'] == 1


def test_a_store_file_that_is_not_the_whole_panorama_is_not_used(city, monkeypatch):
    monkeypatch.setattr(npl, 'is_wrong_frame', lambda native, recorded: recorded == (16384, 8192))
    with pytest.raises(SystemExit, match='panos_needed'):
        run_place(city)


def test_the_second_view_carries_the_label_when_the_first_is_hidden(city):
    first = city.store / 'Pa' / 'Pa0.jpg'
    paint(first, camera(225.0), lambda e, n: np.zeros(np.shape(e)))
    placed, rec, _ = run_place(city)
    p = placed[0]
    assert (p['pano']['pano_id'], p['pano']['capture_date'], p['placement']['view']) == (
        'Pa1', '2014-01', 2)
    assert rec['labels_by_view'] == {'1': 1, '2': 2}
    assert {x['pano']['panorama_id'] for x in ci.read_jsonl(export(city))} == {'Pa1', 'Pc0'}


def test_two_corners_of_one_panorama_each_get_their_own_view(city):
    """Pa0 could carry both corners of a, but its southern half is hidden: corner 1 goes to Pa1."""
    paint(city.store / 'Pa' / 'Pa0.jpg', camera(225.0),
          lambda e, n: np.where(n < 0, cp.UNSEEN, street(e, n)))
    placed = {p['key']: p['pano']['pano_id'] for p in run_place(city)[0]}
    assert (placed['city:res:a#0'], placed['city:res:a#1']) == ('Pa0', 'Pa1')


def test_label_maps_are_cached(city):
    first = run_place(city)[0]
    calls = GreyReader.calls
    assert calls and run_place(city, segmenter=lambda: pytest.fail('segmented again'))[0] == first


def test_export_refuses_placed_labels_that_do_not_match_their_record(city, monkeypatch):
    run_place(city)
    placed = city.build / 'proposals.placed.jsonl'
    good = placed.read_text()
    placed.write_text(good.replace('0.', '0.0', 1))
    with pytest.raises(SystemExit, match='rebuild'):
        export(city)
    placed.write_text(good)
    record = placed.with_suffix('.json')
    rec = json.loads(record.read_text())
    record.write_text(json.dumps({**rec, 'proposals_sha256': '0' * 64}))
    with pytest.raises(SystemExit, match="other proposals"):
        export(city)
    record.write_text(json.dumps({**rec, 'tool': {**rec['tool'], 'dirty': True}}))
    with pytest.raises(SystemExit, match='uncommitted'):
        export(city)
    monkeypatch.setattr(cl, 'tool_version', lambda: {'git_sha': 'b' * 40, 'dirty': True})
    with pytest.raises(SystemExit, match='uncommitted'):
        run_place(city)


def test_a_build_on_the_old_corner_point_is_refused(city):
    path = city.build / 'proposals.jsonl'
    props = ci.read_jsonl(path)
    for p in props:
        del p['label_point']
    ci.write_jsonl_lf(path, props)
    b = json.loads((city.build / 'build.json').read_text())
    b['outputs']['proposals'] = cl.file_record(path)
    (city.build / 'build.json').write_text(json.dumps(b))
    with pytest.raises(SystemExit, match='site-median'):
        run_place(city)


def test_labels_that_were_not_placed_need_a_flag_to_export(city):
    out = city.tmp / 'unplaced.jsonl'
    with pytest.raises(SystemExit, match='not placed on the curb'):
        cl.main(['export', '--dir', str(city.build), '--out', str(out)])
    assert not out.exists()
    cl.main(['export', '--dir', str(city.build), '--out', str(out), '--unplaced'])
    assert ci.read_jsonl(out)


def send_pilot(city):
    """One label placed, exported and sent (POST stubbed by the caller), then all corners placed. The
    send is one the list of sent corners does not have, so --sent is the only lock here."""
    run_place(city, ('labels', 1))
    pilot = export(city, 'pilot.jsonl')
    send_to_ps.process_jsonl_file(str(pilot), URL)
    sent_corners.list_path(URL).unlink()
    run_place(city)
    return pilot


def export_record(city):
    return json.loads((city.build / 'export.json').read_text())


def test_a_full_export_after_a_pilot_leaves_out_what_was_sent(city, monkeypatch, capsys):
    sent = fake_post(monkeypatch)
    pilot = send_pilot(city)
    for say in ((), ('--nothing-sent',)):
        with pytest.raises(SystemExit, match='already sent from .*pilot.jsonl'):
            export(city, 'full.jsonl', say)
    assert not (city.tmp / 'full.jsonl').exists()
    full = export(city, 'full.jsonl', ('--sent', pilot))
    # Pa0 carried a#0 in the pilot, so a#1 cannot go on it: never sent, and listed as such.
    assert export_record(city)['left_out'] == {
        'not_residential': [], 'already_sent': ['city:res:a#0'], 'at_a_sent_place': [],
        'never_sent_but_on_a_sent_pano': ['city:res:a#1'], 'near_another_label': []}
    said = capsys.readouterr().out
    assert '1 corner(s) left out: already sent' in said
    assert '1 corner(s) left out though never sent' in said
    send_to_ps.process_jsonl_file(str(full), URL)
    assert [p['pano']['pano_id'] for p in sent] == ['Pa0', 'Pc0']
    # The next export must name both, though the last one wrote only full.jsonl.
    with pytest.raises(SystemExit, match='full.jsonl.*pilot.jsonl'):
        export(city, 'third.jsonl', ('--nothing-sent',))


def test_a_sent_corner_is_left_out_on_another_panorama_too(city, monkeypatch):
    fake_post(monkeypatch)
    pilot = send_pilot(city)
    paint(city.store / 'Pa' / 'Pa0.jpg', camera(225.0), lambda e, n: np.zeros(np.shape(e)))
    placed = run_place(city, ('work', str(city.tmp / 'work2')))[0]
    assert {p['key']: p['pano']['pano_id'] for p in placed}['city:res:a#0'] == 'Pa1'
    lines = ci.read_jsonl(export(city, 'full.jsonl', ('--sent', pilot)))
    assert {(x['pano']['panorama_id'], d['corner']) for x in lines for d in x['detections']} == {
        ('Pa1', 'city:res:a#1'), ('Pc0', 'city:res:c#0')}
    assert export_record(city)['left_out'] == {
        'not_residential': [], 'already_sent': ['city:res:a#0'], 'at_a_sent_place': [],
        'never_sent_but_on_a_sent_pano': [], 'near_another_label': []}


def test_an_export_of_placed_labels_must_say_what_was_sent(city, monkeypatch):
    """A copy of the build directory, or a pilot exported but not sent yet, leaves this folder
    nothing to notice; so the person must say, every time."""
    fake_post(monkeypatch)
    copy = city.tmp / 'copy'
    shutil.copytree(city.build, copy)
    send_pilot(city)
    city.build = copy
    run_place(city)
    with pytest.raises(SystemExit, match='--sent .*--nothing-sent'):
        export(city, 'full.jsonl', ())
    with pytest.raises(SystemExit) as e:
        export(city, 'full.jsonl', ('--nothing-sent', '--sent', city.tmp / 'pilot.jsonl'))
    assert e.value.code == 2                      # argparse: one or the other
    assert not (city.tmp / 'full.jsonl').exists() and not (copy / 'export.json').exists()


def test_a_pilot_sent_from_a_copy_is_remembered_once_named(city, monkeypatch):
    fake_post(monkeypatch)
    copy = city.tmp / 'copy'
    shutil.copytree(city.build, copy)
    pilot = send_pilot(city)
    city.build = copy
    run_place(city)
    export(city, 'full.jsonl', ('--sent', pilot))
    with pytest.raises(SystemExit, match='already sent from .*pilot.jsonl'):
        export(city, 'third.jsonl')


def look_at(city, name='look.jsonl'):
    cl.main(['export', '--dir', str(city.build), '--unplaced', '--out', str(city.tmp / name)])
    return city.tmp / name


def test_two_unsent_exports_never_hold_the_same_labels(city, monkeypatch):
    sent = fake_post(monkeypatch)
    look_at(city, 'full.jsonl')
    run_place(city, ('labels', 1))
    pilot = export(city, 'pilot.jsonl')            # full.jsonl was only to look at: not sendable
    run_place(city)
    before = (city.build / 'export.json').read_bytes(), (city.tmp / 'full.jsonl').read_bytes()
    with pytest.raises(SystemExit, match='pilot.jsonl.*not sent yet'):
        export(city, 'full.jsonl')
    assert ((city.build / 'export.json').read_bytes(), (city.tmp / 'full.jsonl').read_bytes()) == before
    look_at(city)
    # Each way out the message names: its own name again, gone, or sent first.
    export(city, 'pilot.jsonl')
    pilot.unlink()
    full = export(city, 'full.jsonl')
    look_at(city, 'full.jsonl')                    # the last export to a name is what it holds
    pilot = export(city, 'pilot.jsonl')
    send_to_ps.process_jsonl_file(str(pilot), URL, limit=1)
    assert ci.read_jsonl(export(city, full, ('--sent', pilot))) == []
    assert len(sent) == 1


def test_the_last_export_to_a_name_says_whether_it_can_be_sent(city):
    run_place(city)
    export(city, 'a.jsonl')
    look_at(city, 'a.jsonl')                       # placed, then only to look at
    look_at(city, 'b.jsonl')
    export(city, 'b.jsonl')                        # only to look at, then placed
    with pytest.raises(SystemExit) as e:
        export(city, 'c.jsonl')
    assert 'b.jsonl' in str(e.value) and 'a.jsonl' not in str(e.value)


def test_a_corner_alone_or_a_panorama_alone_is_an_overlap(city):
    """a#0 on Pa0, then on Pa1: no panorama repeats, so the server could not notice either."""
    order = city.tmp / 'order.csv'

    def place(key, **work):
        order.write_text(f'order,key\n1,{key}\n')
        return run_place(city, ('order', str(order)), *work.items())[0][0]['pano']['pano_id']
    assert place('city:res:a#0') == 'Pa0'
    first = export(city, 'first.jsonl')
    assert place('city:res:a#1') == 'Pa0'          # another corner, the same panorama
    with pytest.raises(SystemExit, match='first.jsonl.*not sent yet'):
        export(city, 'second.jsonl')
    paint(city.store / 'Pa' / 'Pa0.jpg', camera(225.0), lambda e, n: np.zeros(np.shape(e)))
    work = {'work': str(city.tmp / 'work2')}
    assert place('city:res:a#0', **work) == 'Pa1'  # the same corner, another panorama
    with pytest.raises(SystemExit, match='first.jsonl.*not sent yet'):
        export(city, 'second.jsonl')
    assert place('city:res:c#0', **work) == 'Pc0'  # neither: both may be sent
    export(city, 'second.jsonl')
    assert first.exists()


def test_an_unsent_overlap_is_refused_beside_a_sent_file_too(city, monkeypatch):
    fake_post(monkeypatch)
    pilot = send_pilot(city)
    export(city, 'full.jsonl', ('--sent', pilot))
    with pytest.raises(SystemExit, match='full.jsonl.*not sent yet'):
        export(city, 'third.jsonl', ('--sent', pilot))
    assert not (city.tmp / 'third.jsonl').exists()


def test_a_look_at_export_needs_no_word_about_sends_and_is_kept_in_the_history(city, monkeypatch):
    fake_post(monkeypatch)
    pilot = send_pilot(city)
    for n in range(4):
        look_at(city, f'look{n}.jsonl')
    assert [Path(x['output']['path']).name for x in export_record(city)['earlier']] == [
        'pilot.jsonl', 'look0.jsonl', 'look1.jsonl', 'look2.jsonl']
    with pytest.raises(SystemExit, match='already sent from .*pilot.jsonl'):
        export(city, 'full.jsonl')


def test_a_path_through_a_link_is_the_same_file(city, monkeypatch):
    """export.json used to keep the path as typed."""
    fake_post(monkeypatch)
    real, link = city.tmp / 'real', city.tmp / 'link'
    real.mkdir()
    link.symlink_to(real)
    run_place(city, ('labels', 1))
    pilot = export(city, link / 'pilot.jsonl')

    def as_typed():
        rec = export_record(city)
        rec['output']['path'] = str(pilot)
        (city.build / 'export.json').write_text(json.dumps(rec))
    as_typed()
    export(city, real / 'pilot.jsonl')             # itself, not a second file
    as_typed()
    send_to_ps.process_jsonl_file(str(pilot), URL)
    run_place(city)
    for name in (link / 'pilot.jsonl', real / 'pilot.jsonl'):
        export(city, 'full.jsonl', ('--sent', name))


def test_every_sent_corner_of_a_panorama_is_read_and_the_counts_are_not_swapped(city, monkeypatch, capsys):
    """Both corners of a were sent on Pa0; now both would go on Pa1. c shares nothing."""
    fake_post(monkeypatch)
    order = city.tmp / 'order.csv'
    order.write_text('order,key\n1,city:res:a#0\n2,city:res:a#1\n')
    run_place(city, ('order', str(order)))
    pilot = export(city, 'pilot.jsonl')
    send_to_ps.process_jsonl_file(str(pilot), URL)
    sent_corners.list_path(URL).unlink()          # so that only --sent knows
    paint(city.store / 'Pa' / 'Pa0.jpg', camera(225.0), lambda e, n: np.zeros(np.shape(e)))
    run_place(city, ('work', str(city.tmp / 'work2')))
    capsys.readouterr()
    full = export(city, 'full.jsonl', ('--sent', pilot))
    assert [x['pano']['panorama_id'] for x in ci.read_jsonl(full)] == ['Pc0']
    said = capsys.readouterr().out
    assert '2 corner(s) left out: already sent' in said and 'never sent' not in said


def test_a_send_that_saved_nothing_is_not_a_send(city, monkeypatch):
    """send_to_ps.py writes "1?" in the sidecar before it posts line 1, and takes it out once it
    takes the line as not saved. So an empty sidecar says no; a "1?" says maybe."""
    held = []

    def failed(payload, url, key=None):
        held.append((city.tmp / 'pilot.jsonl.submitted').read_text())
        return None
    run_place(city, ('labels', 1))
    pilot = export(city, 'pilot.jsonl')
    monkeypatch.setattr(send_to_ps, 'send_to_project_sidewalk', failed)
    send_to_ps.process_jsonl_file(str(pilot), URL)
    sidecar = city.tmp / 'pilot.jsonl.submitted'
    assert held == ['1?\n'] and sidecar.read_bytes() == b''
    # The list of sent corners knows better: the file may only be sent again as it is.
    with pytest.raises(SystemExit, match='not overwritten.*send that file again'):
        export(city, 'pilot.jsonl')
    sent_corners.list_path(URL).unlink()          # a send from before the list
    export(city, 'pilot.jsonl')
    with pytest.raises(SystemExit, match=r'no sign that it was sent.*an empty \.submitted'):
        export(city, 'full.jsonl', ('--sent', pilot))
    sidecar.write_text('1?\n')
    with pytest.raises(SystemExit, match='not overwritten'):
        export(city, 'pilot.jsonl')


def test_a_send_with_a_lost_answer_and_an_odd_409_may_have_been_sent(city, monkeypatch):
    """The server saves the label, its answer is lost, and the retry gets a 409 that does not say
    whose labels it means. The corner must not be let out again on another panorama."""
    run_place(city, ('labels', 1))
    pilot = export(city, 'pilot.jsonl')
    live = []

    def post(url, json=None, headers=None, timeout=None):
        if not live:
            live.append(json['pano']['pano_id'])
            raise send_to_ps.requests.exceptions.ReadTimeout('the answer is lost')
        return SimpleNamespace(status_code=409, ok=False, text='', json=lambda: {'message': 'm'})
    monkeypatch.setattr(send_to_ps.requests, 'post', post)
    monkeypatch.setattr(send_to_ps.time, 'sleep', lambda s: None)
    with pytest.raises(ValueError, match='may or may not be live.*NoCurbRamp labels'):
        send_to_ps.process_jsonl_file(str(pilot), URL)
    assert live == ['Pa0'] and (city.tmp / 'pilot.jsonl.submitted').read_text() == '1?\n'
    sent_corners.list_path(URL).unlink()          # so that only the sidecar knows
    paint(city.store / 'Pa' / 'Pa0.jpg', camera(225.0), lambda e, n: np.zeros(np.shape(e)))
    run_place(city, ('work', str(city.tmp / 'work2')))
    with pytest.raises(SystemExit, match='not overwritten'):
        export(city, 'pilot.jsonl')
    with pytest.raises(SystemExit, match='already sent from .*pilot.jsonl'):
        export(city, 'full.jsonl')
    full = export(city, 'full.jsonl', ('--sent', pilot))
    assert 'city:res:a#0' not in {d['corner'] for x in ci.read_jsonl(full) for d in x['detections']}


def test_a_sent_file_that_is_gone_must_come_back(city, monkeypatch):
    fake_post(monkeypatch)
    pilot = send_pilot(city)
    pilot.unlink()
    with pytest.raises(SystemExit, match='already sent from .*pilot.jsonl'):
        export(city, 'full.jsonl')
    with pytest.raises(SystemExit, match='was sent, but the file is gone.*[Rr]estore'):
        export(city, 'full.jsonl', ('--sent', pilot))


@pytest.mark.parametrize('left', ['.submitted', '.submitted.staging', '.submission.json',
                                  '.type-NoCurbRamp.submitted', '.type-NoCurbRamp.submitted.staging',
                                  '.band-0.3-0.55.submitted.staging'])
def test_any_trace_of_a_send_counts(city, monkeypatch, left):
    """Each file send_to_ps.py writes, and a sidecar renamed as its docs say, on its own."""
    fake_post(monkeypatch)
    pilot = send_pilot(city)
    for f in city.tmp.glob('pilot.jsonl.*'):
        f.unlink()
    (city.tmp / f'pilot.jsonl{left}').write_text('1\n')
    # An export in between must not hide the pilot.
    cl.main(['export', '--dir', str(city.build), '--unplaced', '--sent', str(pilot),
             '--out', str(city.tmp / 'look.jsonl')])
    before = pilot.read_bytes()
    with pytest.raises(SystemExit, match='already sent from .*pilot.jsonl'):
        export(city, 'full.jsonl')
    for say in (('--nothing-sent',), ('--sent', pilot)):
        with pytest.raises(SystemExit, match='not overwritten'):
            export(city, 'pilot.jsonl', say)
    with pytest.raises(SystemExit, match='not overwritten'):
        cl.main(['export', '--dir', str(city.build), '--unplaced', '--out', str(pilot)])
    assert pilot.read_bytes() == before
    export(city, 'full.jsonl', ('--sent', pilot))


def test_an_export_in_between_does_not_hide_a_pilot_sent_after_it(city, monkeypatch):
    fake_post(monkeypatch)
    run_place(city, ('labels', 1))
    pilot = export(city, 'pilot.jsonl')
    for name in ('look.jsonl', 'look2.jsonl'):
        cl.main(['export', '--dir', str(city.build), '--unplaced', '--out', str(city.tmp / name)])
    assert [Path(x['output']['path']).name for x in export_record(city)['earlier']] == [
        'pilot.jsonl', 'look.jsonl']
    send_to_ps.process_jsonl_file(str(pilot), URL)
    run_place(city)
    with pytest.raises(SystemExit, match='already sent from .*pilot.jsonl'):
        export(city, 'full.jsonl')


def test_the_default_output_is_not_overwritten_once_sent(city, monkeypatch):
    fake_post(monkeypatch)
    run_place(city, ('labels', 1))
    out = export(city, city.build / 'results.jsonl')
    send_to_ps.process_jsonl_file(str(out), URL)
    before = out.read_bytes()
    with pytest.raises(SystemExit, match='not overwritten'):
        cl.main(['export', '--dir', str(city.build), '--unplaced'])
    assert out.read_bytes() == before


def test_a_sent_file_must_exist_and_have_been_sent(city):
    run_place(city)
    never = export(city, 'never.jsonl')
    # Another file's sidecars: `never` and `never.jsonl` are not each other's.
    (city.tmp / 'never.jsonl.1.submitted').write_text('1\n')
    (city.tmp / 'other.jsonl.submitted').write_text('1\n')
    for path, why in ((never, 'no sign that it was sent'), (city.tmp, 'not a file'),
                      (city.tmp / 'missing.jsonl', 'not a file')):
        with pytest.raises(SystemExit, match=why):
            export(city, 'full.jsonl', ('--sent', path))
    assert not (city.tmp / 'full.jsonl').exists()
    never.unlink()
    export(city, 'full.jsonl')                    # nothing was sent, so this is allowed


def test_paths_are_recorded_so_that_any_directory_can_read_them(city, monkeypatch):
    fake_post(monkeypatch)
    pilot = send_pilot(city)
    monkeypatch.chdir(city.tmp)
    placed = ['export', '--dir', str(city.build), '--proposals',
              str(city.build / 'proposals.placed.jsonl'), '--endpoint', URL, '--out']
    cl.main(placed + ['full.jsonl', '--sent', 'pilot.jsonl'])
    rec = export_record(city)
    assert rec['output']['path'] == str((city.tmp / 'full.jsonl').resolve())
    assert rec['sent'] == [str(pilot.resolve())]
    # An older record, or one from another machine: its path cannot be looked up from here.
    rec['earlier'][0]['output']['path'] = 'pilot.jsonl'
    (city.build / 'export.json').write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match='full path'):
        cl.main(placed + ['third.jsonl', '--nothing-sent'])


def test_send_to_ps_refuses_a_label_that_was_not_placed(city, monkeypatch, capsys):
    sent = fake_post(monkeypatch)
    look = city.tmp / 'look.jsonl'
    cl.main(['export', '--dir', str(city.build), '--unplaced', '--out', str(look)])
    run_place(city)
    out = export(city)
    lines = ci.read_jsonl(out)
    del lines[1]['detections'][0]['placement']    # one, on the last line: nothing goes out first
    ci.write_jsonl_lf(out, lines)
    before = sorted(p.name for p in city.tmp.iterdir())
    for path in (look, out):
        with pytest.raises(ValueError, match='not placed on the curb'):
            send_to_ps.process_jsonl_file(str(path), URL, ignore_guard=True)
        assert presend_guards.ask_guards(path, URL)[0] == 'refused'
        capsys.readouterr()
        send_to_ps.process_jsonl_file(str(path), URL, dry_run=True)
        assert 'a real run would REFUSE' in capsys.readouterr().out
    assert sent == [] and sorted(p.name for p in city.tmp.iterdir()) == before


def test_only_labels_that_go_out_as_missing_ramps_need_a_placement(tmp_path):
    placed = {'label_type': 'NoCurbRamp', 'placement': {'rule': 'D2'}}
    bare = {'label_type': 'NoCurbRamp'}
    ramp = {'label_type': 'CurbRamp'}
    path = tmp_path / 'results.jsonl'
    for record, ok in (({'detections': [{}]}, True),
                       ({'label_type': 'CurbRamp', 'detections': [{}]}, True),
                       ({'label_types': ['Crosswalk'], 'label_type': 'Crosswalk',
                         'detections': [{'label_type': 'Crosswalk'}]}, True),
                       ({'label_types': ['CurbRamp', 'NoCurbRamp'], 'label_type': None,
                         'detections': [ramp, placed]}, True),
                       ({'label_types': ['NoCurbRamp'], 'label_type': 'NoCurbRamp', 'detections': []}, True),
                       ({'label_types': ['CurbRamp', 'NoCurbRamp'], 'label_type': None,
                         'detections': [ramp, bare]}, False),
                       ({'label_types': ['NoCurbRamp'], 'label_type': 'NoCurbRamp',
                         'detections': [dict(placed, placement=None)]}, False),
                       ({'label_types': ['NoCurbRamp'], 'label_type': 'NoCurbRamp',
                         'detections': [placed, bare]}, False),
                       # No label_types: the whole line goes out as its line-level type.
                       ({'label_type': 'NoCurbRamp', 'detections': [{}]}, False),
                       ({'label_type': 'NoCurbRamp', 'detections': [ramp]}, False),
                       ({'label_types': [], 'detections': [bare]}, False)):
        # Last, a good line: every line counts, not only the last.
        path.write_text('not json\n\n' + json.dumps(record) + '\n' + json.dumps(
            {'label_types': ['NoCurbRamp'], 'label_type': 'NoCurbRamp', 'detections': [placed]}) + '\n')
        if ok:
            send_to_ps.check_missing_ramps_placed(path)
        else:
            with pytest.raises(ValueError, match='1 missing-ramp label'):
                send_to_ps.check_missing_ramps_placed(path)


# ------------------------------------------------------------- the list of corners already sent

def corners_of(path):
    return [(x['pano']['panorama_id'], d['corner']) for x in ci.read_jsonl(path) for d in x['detections']]


def hide_pa0(city):
    """Pa0 shows nothing any more, so the corners of a move to Pa1."""
    paint(city.store / 'Pa' / 'Pa0.jpg', camera(225.0), lambda e, n: np.zeros(np.shape(e)))
    city.work = city.tmp / 'work2'


def listed(url=URL):
    return [json.loads(x) for x in sent_corners.list_path(url).read_text().splitlines()]


def test_a_rebuild_never_exports_a_sent_corner_again(city, monkeypatch, capsys):
    """Another build folder, another file name, another panorama, and the caller's word that nothing
    was sent: the server's list still leaves the corner out."""
    sent = fake_post(monkeypatch)
    run_place(city, ('labels', 1))
    send_to_ps.process_jsonl_file(str(export(city, 'pilot.jsonl')), URL)
    assert 'commit and push' in capsys.readouterr().out
    [row] = listed()
    placed = ci.read_jsonl(city.build / 'proposals.placed.jsonl')[0]
    assert (row['corner'], row['pano_id'], row['lat'], row['lng']) == (
        'city:res:a#0', 'Pa0', placed['placement']['lat'], placed['placement']['lng'])
    assert row['results'] == 'pilot.jsonl' and row['results_sha256'] == ci.sha256_file(city.tmp / 'pilot.jsonl')
    assert re.fullmatch(r'20\d\d-\d\d-\d\dT\d\d:\d\d:\d\dZ', row['sent_at'])

    again = build_in(city, 'build2')
    hide_pa0(again)
    assert run_place(again)[0][0]['pano']['pano_id'] == 'Pa1'
    full = export(again, 'full.jsonl')
    assert corners_of(full) == [('Pa1', 'city:res:a#1'), ('Pc0', 'city:res:c#0')]
    assert export_record(again)['left_out']['already_sent'] == ['city:res:a#0']
    assert export_record(again)['server'] == 'ps.example'
    send_to_ps.process_jsonl_file(str(full), URL)
    assert [s['pano']['pano_id'] for s in sent] == ['Pa0', 'Pa1', 'Pc0']
    assert len(listed()) == 3


def test_a_panorama_in_the_list_carries_no_second_label(city, monkeypatch):
    fake_post(monkeypatch)
    run_place(city, ('labels', 1))
    send_to_ps.process_jsonl_file(str(export(city, 'pilot.jsonl')), URL)
    again = build_in(city, 'build2')
    run_place(again)
    assert corners_of(export(again, 'full.jsonl')) == [('Pc0', 'city:res:c#0')]
    assert export_record(again)['left_out']['never_sent_but_on_a_sent_pano'] == ['city:res:a#1']


def test_another_server_has_its_own_list(city, monkeypatch):
    sent = fake_post(monkeypatch)
    run_place(city)
    out = export(city, url=OTHER_URL)
    send_to_ps.process_jsonl_file(str(out), OTHER_URL)
    again = build_in(city, 'build2')
    run_place(again)
    assert len(corners_of(export(again, 'prod.jsonl'))) == 3
    # The documented way from test to production: the same file, its sidecar put aside.
    (city.tmp / 'results.jsonl.submitted').rename(city.tmp / 'results.jsonl.submitted.staging')
    send_to_ps.process_jsonl_file(str(out), URL)
    assert len(sent) == 4 and len(listed()) == len(listed(OTHER_URL)) == 3


def test_a_saved_label_whose_reply_broke_never_goes_on_a_second_panorama(city, monkeypatch, capsys):
    """The label is saved, the reply fails with a TLS error, which send_to_ps.py takes as not saved,
    and the retry gets a 409. The sidecar ends empty. Then the corner moves to another panorama."""
    run_place(city, ('labels', 1))
    pilot, live = export(city, 'pilot.jsonl'), []

    def post(url, json=None, headers=None, timeout=None):
        if not live:
            live.append(json['pano']['pano_id'])
            raise send_to_ps.requests.exceptions.SSLError('bad record mac')
        body = {'pano_id': 'Pa0', 'label_type': 'NoCurbRamp', 'existing_label_count': 1}
        return SimpleNamespace(status_code=409, ok=False, text='', json=lambda: body)
    monkeypatch.setattr(send_to_ps.requests, 'post', post)
    monkeypatch.setattr(send_to_ps.time, 'sleep', lambda s: None)
    send_to_ps.process_jsonl_file(str(pilot), URL)
    assert 'REFUSED' in capsys.readouterr().out and live == ['Pa0']
    assert (city.tmp / 'pilot.jsonl.submitted').read_bytes() == b''
    assert not (city.tmp / 'pilot.jsonl.submission.json').exists()
    hide_pa0(city)
    run_place(city)
    with pytest.raises(SystemExit, match='not overwritten'):
        export(city, 'pilot.jsonl')
    with pytest.raises(SystemExit, match='already sent from .*pilot.jsonl'):
        export(city, 'full.jsonl')
    full = export(city, 'full.jsonl', ('--sent', pilot))
    assert 'city:res:a#0' not in {c for _, c in corners_of(full)}


def test_the_rows_are_on_disk_before_the_request_and_no_reply_takes_them_out(city, monkeypatch):
    run_place(city)
    out, seen = export(city), []

    def failed(payload, url, key=None):
        seen.append([r['corner'] for r in listed()])
        return None
    monkeypatch.setattr(send_to_ps, 'send_to_project_sidewalk', failed)
    send_to_ps.process_jsonl_file(str(out), URL)
    assert seen == [['city:res:a#0', 'city:res:a#1'], ['city:res:a#0', 'city:res:a#1', 'city:res:c#0']]
    # Sending the same file again is how a failed send is finished. It adds no rows.
    sent = fake_post(monkeypatch)
    send_to_ps.process_jsonl_file(str(out), URL)
    assert len(sent) == 2 and len(listed()) == 3


def test_nothing_is_posted_when_the_list_cannot_be_written(city, monkeypatch):
    sent = fake_post(monkeypatch)
    run_place(city)
    out = export(city)

    def full_disk(path, rows):
        raise OSError('No space left on device')
    monkeypatch.setattr(sent_corners, 'append', full_disk)
    with pytest.raises(ValueError, match='Line 1 was NOT sent.*ps.example.jsonl.*No space left.*Free the disk'):
        send_to_ps.process_jsonl_file(str(out), URL)
    assert sent == [] and (city.tmp / 'results.jsonl.submitted').read_bytes() == b''


def test_a_row_cut_short_by_a_full_disk_is_taken_back(tmp_path, monkeypatch):
    path = tmp_path / 'new' / 'ps.example.jsonl'
    sent_corners.append(path, [{'corner': 'x'}])
    monkeypatch.setattr(sent_corners.os, 'fsync', lambda fd: (_ for _ in ()).throw(OSError('full')))
    with pytest.raises(OSError, match='full'):
        sent_corners.append(path, [{'corner': 'y'}])
    assert path.read_text() == '{"corner": "x"}\n'


def test_two_files_made_before_either_was_sent_do_not_both_go_out(city, monkeypatch, capsys):
    """Two build folders cannot know of each other's exports. The second send can."""
    sent = fake_post(monkeypatch)
    run_place(city, ('labels', 1))
    again = build_in(city, 'build2')
    hide_pa0(again)
    run_place(again)
    first, second = export(city, 'first.jsonl'), export(again, 'second.jsonl')
    send_to_ps.process_jsonl_file(str(first), URL)
    for ignore in (False, True):
        with pytest.raises(ValueError, match='city:res:a#0.*first.jsonl'):
            send_to_ps.process_jsonl_file(str(second), URL, ignore_guard=ignore)
    assert presend_guards.ask_guards(second, URL)[0] == 'refused'
    assert presend_guards.ask_guards(first, URL)[0] == 'nothing left to send'
    capsys.readouterr()
    send_to_ps.process_jsonl_file(str(second), URL, dry_run=True)
    assert 'a real run would REFUSE' in capsys.readouterr().out and len(listed()) == 1
    assert len(sent) == 1 and not (city.tmp / 'second.jsonl.submitted').exists()
    send_to_ps.process_jsonl_file(str(second), OTHER_URL)      # not that server's labels
    assert len(sent) == 3


def test_a_renumbered_corner_at_the_same_place_is_the_same_corner(city, monkeypatch, capsys):
    """A rebuild on newer streets can give a corner another number, or its intersection another id."""
    fake_post(monkeypatch)
    order = city.tmp / 'order.csv'
    order.write_text('order,key\n1,city:res:c#0\n')
    run_place(city, ('order', str(order)))
    send_to_ps.process_jsonl_file(str(export(city, 'pilot.jsonl')), URL)
    units = ci.read_jsonl(city.tmp / 'corners_full.jsonl')
    units[2]['corners'][0]['corner'] = 3
    ci.write_jsonl_lf(city.tmp / 'corners_full.jsonl', units)
    again = build_in(city, 'build2')
    placed = run_place(again)[0]
    assert [p['key'] for p in placed] == ['city:res:a#0', 'city:res:a#1', 'city:res:c#3']
    full = export(again, 'full.jsonl')
    assert [c for _, c in corners_of(full)] == ['city:res:a#0', 'city:res:a#1']
    left_out = export_record(again)['left_out']
    # Matched by place only, so it says with what: a wrong match must be findable.
    assert left_out['already_sent'] == left_out['never_sent_but_on_a_sent_pano'] == []
    assert left_out['at_a_sent_place'] == [{'corner': 'city:res:c#3', 'sent_as': 'city:res:c#0', 'apart_m': 0.0}]
    assert '1 corner(s) left out: within 7 m of a label sent under another id' in capsys.readouterr().out


def label(corner, place=(None, None), pano='P'):
    return {'corner': corner, 'lat': place[0], 'lng': place[1], 'pano_id': pano}


def test_same_place_is_within_seven_metres():
    held = sent_corners.SentCorners(URL)
    held.rows = [{**row, 'results_sha256': '0'} for row in (
        label('x#0', at(0, 0)), label('further#0', at(-12.5, -3.9)), label('old#1'), label('north', (70.0, 25.0)))]
    labels = [label('x#0', at(400, 400)), label('old#1', at(300, 0)), label('near', at(-5.6, -3.9)),
              label('far', at(5, 5.1)), label('far2', at(-300, 0)), label('nowhere'),
              label('half', (at(0, 0)[0], None)),
              # one server can hold cities far apart: 6.8 m and 7.6 m at 70 degrees north
              label('north6', (70.0, 25.00018)), label('north7', (70.0, 25.0002))]
    found = {key: (row['corner'], apart) for key, (row, apart) in held.already_sent(labels).items()}
    assert found.keys() == {'x#0', 'old#1', 'near', 'north6'}
    assert found['x#0'] == ('x#0', None) and found['old#1'] == ('old#1', None)
    assert found['near'] == ('x#0', pytest.approx(6.82, abs=0.02))      # the nearer of the two
    assert found['north6'] == ('north', pytest.approx(6.85, abs=0.02))
    held.rows = []
    assert held.already_sent(labels) == {}


@pytest.mark.parametrize('url, name', [
    ('https://PS.example/ai/submitLabelsOnPano', 'ps.example.jsonl'),
    ('https://ps.example:443/ai/submitLabelsOnPano/', 'ps.example.jsonl'),
    ('http://user:secret@ps.example./x', 'ps.example.jsonl'),
    ('http://localhost:9000/ai/submitLabelsOnPano', 'localhost_9000.jsonl'),
    ('http://ps.example:443/', 'ps.example_443.jsonl'),
    ('http://[::1]:9000/', '__1_9000.jsonl')])
def test_a_server_is_its_host_and_port(url, name):
    assert sent_corners.list_path(url).name == name


@pytest.mark.parametrize('url', ['ps.example', 'https:///ai', 'http://ps.example:port/'])
def test_an_endpoint_without_a_host_is_refused(city, url):
    run_place(city)
    with pytest.raises(SystemExit, match='not a server address'):
        export(city, url=url)


def test_placed_labels_must_name_their_server(city):
    run_place(city)
    with pytest.raises(SystemExit, match='name the server.*--endpoint'):
        cl.main(['export', '--dir', str(city.build), '--proposals', str(city.build / 'proposals.placed.jsonl'),
                 '--out', str(city.tmp / 'x.jsonl'), '--nothing-sent'])
    assert not (city.tmp / 'x.jsonl').exists()


@pytest.mark.parametrize('damage', ['{"corner": "x', 'null\n', '{"pano_id": "Pa0"}\n', '<<<<<<< HEAD\n',
                                    # edited by hand, its place lost
                                    '{"corner": "x", "pano_id": "P", "results": "r", "results_sha256": "0"}\n',
                                    # no file, no panorama, half a place, a place that is no number
                                    *('{"corner": "x", "lat": 1, "lng": 1, "pano_id": "P", "results": "r", '
                                      '"results_sha256": "0"}\n'.replace(*gone) for gone in (
                                          ('"0"', '""'), ('"P"', 'null'), ('"lng": 1', '"lng": null'),
                                          ('"lat": 1', '"lat": null'),
                                          ('"lat": 1', '"lat": "1"'), ('"lat": 1', '"lat": NaN'))),
                                    # whole, but for its newline: more digits may have followed
                                    '{"corner": "x", "lat": 1, "lng": 1, "pano_id": "P", "sent_at": null, '
                                    '"results": "r", "results_sha256": "0"}'])
def test_a_damaged_list_stops_the_export_and_the_send(city, monkeypatch, damage):
    sent = fake_post(monkeypatch)
    run_place(city)
    out = export(city)
    path = sent_corners.list_path(URL)
    path.parent.mkdir()
    path.write_text(damage)
    with pytest.raises(SystemExit, match='ps.example.jsonl line 1'):
        export(city, 'full.jsonl')
    with pytest.raises(ValueError, match='ps.example.jsonl line 1'):
        send_to_ps.process_jsonl_file(str(out), URL)
    assert sent == [] and path.read_text() == damage


def test_a_label_without_a_corner_or_a_place_is_not_sent(city, monkeypatch):
    sent = fake_post(monkeypatch)
    run_place(city)
    out = export(city)
    good = ci.read_jsonl(out)
    for spoil in (lambda d, _: d.pop('corner'), lambda d, _: d['placement'].pop('lat'),
                  lambda d, _: d['placement'].update(lng=None), lambda d, _: d.update(placement='D2'),
                  lambda d, _: d.update(corner=7), lambda d, _: d.update(corner=['x']),
                  lambda _, pano: pano.update(panorama_id='')):
        lines = json.loads(json.dumps(good))
        spoil(lines[1]['detections'][0], lines[1]['pano'])
        ci.write_jsonl_lf(out, lines)
        with pytest.raises(ValueError, match='1 missing-ramp label.*no corner id, panorama id or position'):
            send_to_ps.process_jsonl_file(str(out), URL)
    for broken in ('{"detections": [', json.dumps({**good[1], 'pano': 'Pc0'})):
        out.write_text(json.dumps(good[0]) + '\n' + broken + '\n')
        with pytest.raises(ValueError, match='results.jsonl line 2 cannot be read'):
            send_to_ps.process_jsonl_file(str(out), URL)
    assert sent == []


def test_other_label_types_neither_read_nor_write_a_list(city, monkeypatch):
    sent = fake_post(monkeypatch)
    monkeypatch.setattr(sent_corners, 'SentCorners', lambda url: pytest.fail('read for a CurbRamp file'))
    send_to_ps.process_jsonl_file(str(city.tmp / 'run' / 'results.jsonl'), URL)
    assert len(sent) == 4 and not sent_corners.folder().exists()


def test_a_file_sent_before_the_list_can_be_added_to_it(city, monkeypatch, capsys):
    fake_post(monkeypatch)
    pilot = send_pilot(city)
    say = ['add-sent', '--endpoint', URL, str(pilot)]
    cl.main(say)
    cl.main(say)
    assert '1 corner(s)' in capsys.readouterr().out
    [row] = listed()
    record = json.loads((city.tmp / 'pilot.jsonl.submission.json').read_text())
    assert row['corner'] == 'city:res:a#0' and row['results_sha256'] == record['sha256']
    assert row['sent_at'] is None                 # nobody knows when; not the time of this command
    again = build_in(city, 'build2')
    run_place(again)
    assert corners_of(export(again, 'full.jsonl')) == [('Pc0', 'city:res:c#0')]
    never = look_at(city, 'never.jsonl')
    with pytest.raises(SystemExit, match='no sign that it was sent'):
        cl.main(['add-sent', '--endpoint', URL, str(never)])
    # The six smoke labels had no placement: known by their id only.
    (city.tmp / 'never.jsonl.submitted').write_text('1\n')
    cl.main(['add-sent', '--endpoint', OTHER_URL, str(never)])
    assert {r['lat'] for r in listed(OTHER_URL)} == {None} and len(listed(OTHER_URL)) == 4


def test_add_sent_refuses_what_could_not_be_read_back(city, monkeypatch):
    fake_post(monkeypatch)
    pilot = send_pilot(city)
    good = ci.read_jsonl(pilot)
    for spoil in (lambda x: x['detections'][0].pop('corner'), lambda x: x['pano'].update(panorama_id=''),
                  lambda x: x['detections'][0]['placement'].update(lng=None)):
        bad = json.loads(json.dumps(good[0]))
        spoil(bad)
        ci.write_jsonl_lf(pilot, [*good, bad])
        with pytest.raises(SystemExit, match='pilot.jsonl.*not a whole row'):
            cl.main(['add-sent', '--endpoint', URL, str(pilot)])
        assert not sent_corners.list_path(URL).exists()   # nothing of the file, not only not that line


# ------------------------------------------------------------- residential corners only

@pytest.fixture
def arterial(city):
    """The same city with c on an arterial."""
    units = ci.read_jsonl(city.tmp / 'corners_full.jsonl')
    units[2]['type'] = 'arterial'
    ci.write_jsonl_lf(city.tmp / 'corners_full.jsonl', units)
    return build_in(city, 'build2')


def test_only_residential_corners_are_drawn_placed_and_exported(arterial, monkeypatch, capsys):
    out = arterial.tmp / 'order.csv'

    def drawn(*extra):
        npl.main(['draw', '--dir', str(arterial.build), '--out', str(out), *extra])
        return {r['key'].split('#')[0] for r in csv.DictReader(open(out))}
    assert drawn() == {'city:res:a', 'city:res:b'}
    assert json.loads(out.with_suffix('.json').read_text())['strata'] == ['residential']
    assert [p['key'] for p in run_place(arterial)[0]] == ['city:res:a#0', 'city:res:a#1']
    # Other corners can be placed for a study, by an order that asks for them. They are not exported.
    assert drawn('--stratum', 'arterial') == {'city:res:c'}
    out.write_text('order,key\n1,city:res:c#0\n2,city:res:a#0\n')
    assert len(run_place(arterial, ('order', str(out)))[0]) == 2
    capsys.readouterr()
    assert corners_of(export(arterial)) == [('Pa0', 'city:res:a#0')]
    assert export_record(arterial)['left_out']['not_residential'] == ['city:res:c#0']
    assert '1 corner(s) left out: not residential' in capsys.readouterr().out
    assert ('Pc0', 'city:res:c#0') in corners_of(look_at(arterial, 'look.jsonl'))     # to look at, not to send


# ------------------------------------------------------------- a send record that git keeps

def git(at, *say):
    return subprocess.run(['git', '-C', str(at), '-c', 'user.name=x', '-c', 'user.email=x@x', *map(str, say)],
                          check=True, capture_output=True)


def test_a_file_to_send_goes_where_git_keeps_its_record(city, monkeypatch, git_keeps=sent_corners.git_keeps):
    monkeypatch.setattr(sent_corners, 'git_keeps', git_keeps)
    run_place(city)
    with pytest.raises(SystemExit, match='git would not keep .*results.jsonl.submission.json.*runs/<name>/'):
        export(city)
    assert not (city.tmp / 'results.jsonl').exists()
    look_at(city)
    for out, ok in (('runs/town_nocurbramp/results.jsonl', True), ('runs/town/pilot.jsonl', True),
                    ('runs/town/pilot/results.jsonl', False), ('runs/results.jsonl', False)):
        assert git_keeps(cl.REPO_ROOT / f'{out}.submission.json') is ok, out
    # Another repository that keeps the record will do. The main checkout must keep the list.
    other = city.tmp / 'other'
    git(city.tmp, 'init', '-q', other)
    (other / '.gitignore').write_text('lists/\n')
    monkeypatch.setattr(sent_corners, 'folder', lambda: other / 'lists')
    with pytest.raises(SystemExit, match='git would not keep .*lists/ps.example.jsonl.*main checkout up to date'):
        export(city, 'other/area/results.jsonl')
    monkeypatch.setattr(sent_corners, 'folder', lambda: other / 'sent')
    export(city, 'other/area/results.jsonl')


def test_no_results_file_goes_into_the_folder_of_the_lists(city):
    """It would replace a server's list, or be read as one and stop every export and send."""
    run_place(city)
    path = sent_corners.list_path(URL)
    path.parent.mkdir()
    path.write_text('')
    for say in (export, look_at):
        for name in (path, path.with_name('results.jsonl'), path.parent, f'worktree/runs/{path.parent.name}/{path.name}'):
            with pytest.raises(SystemExit, match='only the lists'):
                say(city, name)
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_export_and_send_say_how_many_corners_the_list_holds(city, monkeypatch, capsys):
    """The list is a file of the main checkout's branch: on another branch it is gone, and looks empty."""
    fake_post(monkeypatch)
    run_place(city, ('labels', 1))
    path, warning = sent_corners.list_path(URL), 'if labels were ever sent to this server, stop'
    pilot = export(city, 'pilot.jsonl')
    said = capsys.readouterr().out
    assert f'Sent corners: 0 in {path}\n' in said and warning in said
    send_to_ps.process_jsonl_file(str(pilot), URL)
    said = capsys.readouterr().out
    assert f'Sent corners: 0 in {path}\n' in said and warning in said
    send_to_ps.process_jsonl_file(str(pilot), URL)
    said = capsys.readouterr().out
    assert f'Sent corners: 1 in {path}\n' in said and warning not in said
    run_place(city)
    export(city, 'full.jsonl', ('--sent', pilot))
    said = capsys.readouterr().out
    assert f'Sent corners: 1 in {path}\n' in said and warning not in said


def test_export_refuses_the_list_folder_in_any_letter_case(city, monkeypatch):
    """Mac and Windows disks take _SENT_CORNERS for _sent_corners, so the export would replace a list."""
    run_place(city)
    lists = city.tmp / 'runs' / '_sent_corners'
    monkeypatch.setattr(sent_corners, 'folder', lambda: lists)
    for name in ('_sent_corners', '_SENT_CORNERS', '_Sent_Corners'):
        out = lists.parent / name / 'ps.example.jsonl'
        with pytest.raises(SystemExit, match='holds only the lists of sent corners'):
            cl.main(['export', '--dir', str(city.build), '--proposals',
                     str(city.build / 'proposals.placed.jsonl'), '--endpoint', URL, '--nothing-sent',
                     '--out', str(out)])
        assert not out.exists()


def test_a_label_with_half_a_position_is_near_nothing():
    here = {'corner': 'a', 'pano_id': 'p1', 'lat': 47.0, 'lng': -122.0}
    for half in ({'lng': None}, {'lat': None}, {'lat': None, 'lng': None}):
        other = {**here, 'corner': 'b', 'pano_id': 'p2', **half}
        assert sent_corners.nearest(here, [other]) is None and sent_corners.nearest(other, [here]) is None
        assert sent_corners.twin(here, [other, {**here, 'pano_id': 'p3'}])[1]['pano_id'] == 'p3'


def test_git_keeps_the_list_of_sent_corners():
    assert sent_corners.git_keeps(cl.REPO_ROOT / 'runs/_sent_corners/ps.example.jsonl')


def test_every_worktree_uses_the_list_of_the_main_checkout(tmp_path, monkeypatch):
    main, tree = tmp_path / 'main', tmp_path / 'tree'
    git(tmp_path, 'init', '-q', main)
    git(main, 'commit', '-q', '--allow-empty', '-m', 'x')
    git(main, 'worktree', 'add', '-q', tree)
    for at_ in (main, tree):
        monkeypatch.setattr(sent_corners, '__file__', str(at_ / 'sent_corners.py'))
        assert real_folder_of_sent_corners() == main.resolve() / 'runs' / '_sent_corners'
    monkeypatch.setattr(sent_corners, '__file__', str(tmp_path / 'sent_corners.py'))     # no git: do not guess
    with pytest.raises(sent_corners.SentListError, match='main checkout'):
        real_folder_of_sent_corners()


# ------------------------------------------------------------- two sends, one file, one photo

def test_two_sends_at_the_same_time_do_not_both_send_a_corner(city, monkeypatch, capsys):
    """The other send starts after this one has read the list and before it writes."""
    run_place(city, ('labels', 1))
    again = build_in(city, 'build2')
    hide_pa0(again)
    run_place(again)
    first, second = export(city, 'first.jsonl'), export(again, 'second.jsonl')
    sent, check = fake_post(monkeypatch), sent_corners.SentCorners.check

    def check_then_the_other_send(self, path, digest):
        check(self, path, digest)
        if path.name == 'first.jsonl':
            send_to_ps.process_jsonl_file(str(second), URL)
    monkeypatch.setattr(sent_corners.SentCorners, 'check', check_then_the_other_send)
    with pytest.raises(ValueError, match='Line 1 was NOT sent.*city:res:a#0.*second.jsonl') as e:
        send_to_ps.process_jsonl_file(str(first), URL)
    assert 'disk' not in str(e.value)
    assert [s['pano']['pano_id'] for s in sent] == ['Pa1', 'Pc0'] and len(listed()) == 3
    assert (city.tmp / 'first.jsonl.submitted').read_bytes() == b''


def test_one_process_at_a_time_writes_a_list(tmp_path):
    """The lock is held from the reading to the writing."""
    code = ('import sys, sent_corners as s\nfrom pathlib import Path\n'
            'with s.locked(Path(sys.argv[1])):\n    print("held", flush=True)\n    sys.stdin.readline()\n')
    path = sent_corners.list_path(URL)
    other = subprocess.Popen([sys.executable, '-c', code, str(path)], cwd=cl.REPO_ROOT, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert other.stdout.readline() == 'held\n'
        held = sent_corners.SentCorners(URL)
        line = {'pano': {'panorama_id': 'P'}, 'label_types': ['NoCurbRamp'], 'detections': [
            {'label_type': 'NoCurbRamp', 'corner': 'x', 'placement': {'lat': 1.0, 'lng': 1.0}}]}
        writer = threading.Thread(target=held.add, args=([line], 'r', '0'))
        writer.start()
        writer.join(0.3)
        assert writer.is_alive() and not path.exists()
    finally:
        other.communicate('\n')
    writer.join(10)
    assert [r['corner'] for r in listed()] == ['x']


def two_lines(city, out, change):
    """The exported file, changed: line 1 holds a#0 and a#1 on Pa0, line 2 c#0 on Pc0."""
    lines = ci.read_jsonl(out)
    change(lines[0]['detections'], lines[1]['detections'][0])
    path = city.tmp / 'changed.jsonl'
    ci.write_jsonl_lf(path, lines)
    return path


def test_a_corner_twice_in_one_file_is_refused_before_the_first_request(city, monkeypatch):
    sent = fake_post(monkeypatch)
    run_place(city)
    out = export(city)
    a0 = ci.read_jsonl(out)[0]['detections'][0]['placement']

    def near(metres):
        lat, lng = geo.LocalFrame(a0['lat'], a0['lng']).to_latlng(metres, 0)
        return lambda first, second: second['placement'].update(lat=lat, lng=lng)
    for change in (lambda first, second: second.update(corner='city:res:a#0'),
                   lambda first, second: first[1].update(corner='city:res:a#0'), near(6.9)):
        with pytest.raises(ValueError, match='changed.jsonl.*corner twice.*city:res:a#0 on pano Pa0'):
            send_to_ps.process_jsonl_file(str(two_lines(city, out, change)), URL)
    assert sent == [] and not sent_corners.list_path(URL).exists()
    good = two_lines(city, out, near(7.2))
    good.write_text(good.read_text() + '\n')          # a blank line is no reason to refuse
    send_to_ps.process_jsonl_file(str(good), URL)
    assert len(sent) == 2


def test_export_leaves_out_the_second_of_two_near_corners(city, monkeypatch, capsys):
    """send_to_ps.py refuses a file with both, so exporting again would give the same file for ever."""
    sent = fake_post(monkeypatch)
    run_place(city)
    path, rec_path = city.build / 'proposals.placed.jsonl', city.build / 'proposals.placed.json'

    def exported(metres, stratum='residential'):
        """a#1 is on a#0's own panorama, 1 m from it; c#0 is on another, this far from a#0."""
        placed = ci.read_jsonl(path)
        frame = geo.LocalFrame(placed[0]['placement']['lat'], placed[0]['placement']['lng'])
        for p, east in zip(placed[1:], (-1, metres)):
            p['placement'].update(zip(('lat', 'lng'), frame.to_latlng(east, 0)))
        placed[0]['stratum'] = placed[1]['stratum'] = stratum
        ci.write_jsonl_lf(path, placed)
        rec = json.loads(rec_path.read_text())
        rec['output'] = cl.file_record(path)
        rec_path.write_text(json.dumps(rec))
        return [c for _, c in corners_of(export(city))], export_record(city)['left_out']['near_another_label']
    assert exported(7.2) == (['city:res:a#0', 'city:res:a#1', 'city:res:c#0'], [])
    assert exported(6.8, 'arterial') == (['city:res:c#0'], [])       # nothing is lost to a label that stays out
    capsys.readouterr()
    assert exported(6.8) == (['city:res:a#0', 'city:res:a#1'], [
        {'corner': 'city:res:c#0', 'kept': 'city:res:a#0', 'apart_m': pytest.approx(6.8, abs=0.02)}])
    assert '1 corner(s) left out: within 7 m of another label of this file' in capsys.readouterr().out
    send_to_ps.process_jsonl_file(str(city.tmp / 'results.jsonl'), URL)
    assert len(sent) == 1
    assert f'Sent corners: 0 in {sent_corners.list_path(URL)}' in capsys.readouterr().out


def test_two_ramps_of_one_corner_in_one_photo_both_go_out(city, monkeypatch):
    sent = fake_post(monkeypatch)
    run_place(city)

    def close(first, second):
        first[1]['placement'] = dict(first[0]['placement'])
    send_to_ps.process_jsonl_file(str(two_lines(city, export(city), close)), URL)
    assert [len(s['labels']) for s in sent] == [2, 1]


def test_the_sender_knows_a_renumbered_corner_by_its_place(city, monkeypatch):
    sent = fake_post(monkeypatch)
    run_place(city)
    out = export(city)
    renumbered = two_lines(city, out, lambda first, second: second.update(corner='city:res:c#9'))
    ci.write_jsonl_lf(renumbered, ci.read_jsonl(renumbered)[1:])
    lines = ci.read_jsonl(renumbered)
    lines[0]['pano']['panorama_id'] = 'Pc9'
    ci.write_jsonl_lf(renumbered, lines)
    send_to_ps.process_jsonl_file(str(out), URL)
    with pytest.raises(ValueError, match=r'city:res:c#9.*city:res:c#0 \(0.0 m away\)'):
        send_to_ps.process_jsonl_file(str(renumbered), URL)
    assert len(sent) == 2


def test_a_photo_sent_from_another_file_is_refused_before_its_corner_is_listed(city, monkeypatch):
    """The server would answer 409, and the corner would stay in the list without ever being live."""
    sent = fake_post(monkeypatch)
    run_place(city)
    out = export(city)
    lines = ci.read_jsonl(out)
    for name, keep in (('first.jsonl', 0), ('second.jsonl', 1)):
        ci.write_jsonl_lf(city.tmp / name, [{**lines[0], 'detections': [lines[0]['detections'][keep]]}])
    send_to_ps.process_jsonl_file(str(city.tmp / 'first.jsonl'), URL)
    with pytest.raises(ValueError, match='city:res:a#1.*pano Pa0.*first.jsonl'):
        send_to_ps.process_jsonl_file(str(city.tmp / 'second.jsonl'), URL)
    assert len(sent) == 1 and [r['corner'] for r in listed()] == ['city:res:a#0']


def test_a_label_held_back_is_not_listed(city, monkeypatch):
    sent = fake_post(monkeypatch)
    run_place(city)
    held = two_lines(city, export(city), lambda first, second: first[0].update(hold='look again'))
    send_to_ps.process_jsonl_file(str(held), URL)
    assert [len(s['labels']) for s in sent] == [1, 1]
    assert [r['corner'] for r in listed()] == ['city:res:a#1', 'city:res:c#0']


def test_a_mark_that_cannot_be_taken_back_is_reported(city, monkeypatch):
    """The list cannot be written, and then neither can the sidecar."""
    sent = fake_post(monkeypatch)
    run_place(city)
    out = export(city)

    def fail(*_a):
        raise OSError('gone')
    monkeypatch.setattr(sent_corners, 'append', fail)
    monkeypatch.setattr(send_to_ps, 'settle',
                        lambda *a: (_ for _ in ()).throw(send_to_ps.SidecarNotWritten('gone')))
    with pytest.raises(ValueError, match="Line 1 was NOT sent.*results.jsonl.submitted could not be written.*'\\?'"):
        send_to_ps.process_jsonl_file(str(out), URL)
    assert sent == []


def test_missing_ramps_of_a_mixed_file_are_listed_and_checked(city, monkeypatch):
    """export writes no such file, but send_to_ps.py sends them, one request per type."""
    sent = fake_post(monkeypatch)
    run_place(city)
    lines = ci.read_jsonl(export(city))
    for x in lines:
        x['label_types'] = ['CurbRamp', 'NoCurbRamp']
        x['models'] = {t: x.get('models', {}).get('NoCurbRamp') or x['provenance'] for t in x['label_types']}
        x['detections'].append({'x_normalized': 0.2, 'y_normalized': 0.6, 'confidence': 0.9,
                                'label_type': 'CurbRamp'})
    mixed, again = city.tmp / 'mixed.jsonl', city.tmp / 'again.jsonl'
    ci.write_jsonl_lf(mixed, lines)
    send_to_ps.process_jsonl_file(str(mixed), URL)
    assert len(sent) == 4
    assert [r['corner'] for r in listed()] == ['city:res:a#0', 'city:res:a#1', 'city:res:c#0']
    ci.write_jsonl_lf(again, lines[1:])
    with pytest.raises(ValueError, match='city:res:c#0.*mixed.jsonl'):
        send_to_ps.process_jsonl_file(str(again), URL)
    assert len(sent) == 4


def test_a_file_in_any_servers_list_was_sent(city, monkeypatch):
    fake_post(monkeypatch)
    run_place(city)
    out, other = export(city), city.tmp / 'other.jsonl'
    ci.write_jsonl_lf(other, ci.read_jsonl(out)[1:])
    # ps-test.example sorts before ps.example, and neither is the first in the folder.
    send_to_ps.process_jsonl_file(str(other), 'https://a.example/x')
    send_to_ps.process_jsonl_file(str(out), URL)
    for side in city.tmp.glob('*.sub*'):
        side.unlink()
    assert cl.was_sent(out) and cl.was_sent(other) and not cl.was_sent(city.tmp / 'run' / 'results.jsonl')


def test_export_compares_the_placed_label_not_the_map_point(city):
    """Placement can move a label more than 7 m, so the map point says nothing about what is live."""
    c = next(p for p in run_place(city)[0] if p['key'] == 'city:res:c#0')
    frame, spot = geo.LocalFrame(c['lat'], c['lng']), c['placement']
    e, n = frame.to_enu(spot['lat'], spot['lng'])
    away = 4.5 / math.hypot(e, n)
    lat, lng = frame.to_latlng(e * (1 + away), n * (1 + away))
    assert math.hypot(e, n) + 4.5 > sent_corners.SAME_PLACE_M
    row = {'corner': 'old#7', 'lat': lat, 'lng': lng, 'pano_id': 'P', 'sent_at': None, 'results': 'r',
           'results_sha256': '0'}
    sent_corners.append(sent_corners.list_path(URL), [row])
    export(city)
    [match] = export_record(city)['left_out']['at_a_sent_place']
    assert match == {'corner': 'city:res:c#0', 'sent_as': 'old#7', 'apart_m': pytest.approx(4.5, abs=0.02)}


# ------------------------------------------------------------- inputs that changed since the build

def test_changed_inputs_stop_the_placement_and_the_export(city):
    run_place(city)
    table, results = city.tmp / 'corners_full.jsonl', city.tmp / 'run' / 'results.jsonl'
    for path, what, steps in ((table, 'corners_full', (run_place,)),
                              (results, 'results of run run', (run_place, export))):
        good = path.read_bytes()
        path.write_bytes(good + b'\n')          # still readable, so only its hash can tell
        for step in steps:
            with pytest.raises(SystemExit, match=f'{what}: .*has sha256'):
                step(city)
        path.write_bytes(good)
    assert not (city.tmp / 'results.jsonl').exists()
    run_place(city)
    export(city)


def test_the_sidewalk_seen_in_an_unusable_view_counts():
    """The first view sees the sidewalk but not the curb; the second the curb, and no sidewalk."""
    first = view(camera(0.0), lambda e, n: np.where(street(e, n) == cp.WALK, cp.WALK, cp.UNSEEN))
    second = view(camera(0.0), lambda e, n: street(e, n, walk=False))
    assert place(first) == (None, 'no_usable_view') and place(second) == (None, 'no_sidewalk_seen')
    spot, why = place(first, second)
    assert why is None and spot.view == 1 and spot.walk_m2 >= cp.MIN_WALK_M2
