"""A store JPEG that is not the whole panorama is never used, and always counted (#238).

store_frame.py holds the rule; the rest pins it in each script that opens store files:
site_explorer (both crop cutters, and the two bundle builders that call them),
nosidewalk_sides, harvest_review_sheet and label_frame_beta. detect_from_store,
build_crosswalk_gate and provenance_gate have their own test files.

The files here are 13:16 cuts at half size (6656x3328 of 8192x4096), which the rule treats
as the real 13312x6656 ones and which decode in a quarter of the time.
"""
import csv
import gzip
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

import store_frame as sf

REPO = Path(__file__).resolve().parents[1]
WHOLE, CUT = (8192, 4096), (6656, 3328)
REAL_WHOLE, REAL_CUT = (16384, 8192), (13312, 6656)


def write_pano(root, pano_id, size, city=None, grey=120):
    d = root / (city or '') / pano_id[:2]
    d.mkdir(parents=True, exist_ok=True)
    Image.new('L', size, grey).save(d / f'{pano_id}.jpg')


# ------------------------------------------------------------------------------ the rule

@pytest.mark.parametrize('native, recorded, want', [
    (REAL_CUT, REAL_WHOLE, sf.WRONG_FRAME),              # the top-left 26x13 tiles
    (REAL_WHOLE, REAL_CUT, sf.WRONG_FRAME),              # black filler right and below
    (REAL_WHOLE, (3328, 1664), sf.WRONG_FRAME),
    (CUT, WHOLE, sf.WRONG_FRAME),
    ((13312, 8192), REAL_WHOLE, sf.WRONG_FRAME),         # cut on one side only
    ((4096, 2300), REAL_WHOLE, sf.WRONG_FRAME),          # another shape, at any size
    ((5000, 2500), REAL_WHOLE, sf.WRONG_FRAME),          # narrow, but still a native width
    (REAL_WHOLE, (15000, 7500), sf.WRONG_FRAME),         # an eighth of a halving off
    ((16384, 8110), REAL_WHOLE, sf.WRONG_FRAME),         # 1% too wide a shape
    ((16384, 8160), REAL_WHOLE, sf.UNVERIFIED),          # 0.4%: rounding
    (REAL_WHOLE, REAL_WHOLE, sf.WHOLE),
    (REAL_CUT, REAL_CUT, sf.WHOLE),                      # a pano that really is that size
    ((5760, 2880), (5760, 2880), sf.WHOLE),
    ((13312, 6656), ('13312.0', '6656'), sf.WHOLE),      # as a CSV holds it
    ((8192, 4096), REAL_WHOLE, sf.UNVERIFIED),           # Street View's own half size
    (REAL_WHOLE, (8192, 4096), sf.UNVERIFIED),
    ((4096, 2048), REAL_CUT, sf.UNVERIFIED),             # a resized copy: width proves nothing
    ((4999, 2500), REAL_WHOLE, sf.UNVERIFIED),
    (REAL_CUT, None, sf.UNVERIFIED), (REAL_CUT, (None, None), sf.UNVERIFIED),
    (REAL_CUT, ('', ''), sf.UNVERIFIED), (REAL_CUT, (0, 0), sf.UNVERIFIED), (REAL_CUT, (16384, 0), sf.UNVERIFIED),
    (REAL_CUT, (math.nan, math.nan), sf.UNVERIFIED), (REAL_CUT, (math.inf, 1), sf.UNVERIFIED),
    ((None, None), REAL_WHOLE, sf.UNVERIFIED)])
def test_the_rule(native, recorded, want):
    assert sf.frame_status(native, recorded) == want
    assert sf.is_wrong_frame(native, recorded) == (want == sf.WRONG_FRAME)


def test_sizes_whose_unlabelled_measurements_are_not_trusted():
    assert [sf.can_be_wrong_frame(s) for s in
            (REAL_WHOLE, REAL_CUT, (3328, 1664), (5760, 2880), (None, None))] == \
        [True, True, True, False, False]


def test_the_counts_say_zero_too():
    assert sf.frame_counts_text([]) == \
        '0 refused (not the whole panorama), 0 of the 0 used not checkable by size'
    assert sf.frame_counts_text([sf.WRONG_FRAME] * 2 + [sf.UNVERIFIED] + [sf.WHOLE] * 3) == \
        '2 refused (not the whole panorama), 1 of the 4 used not checkable by size'


# ------------------------------------------------------------- site_explorer's crop cutters

REASON = 'not the whole panorama: the file is 6656x3328, the pano 8192x4096'


def crop_job(tmp_path):
    """One item per case; 'cuCUT' carries two labels, one of which records the cut size."""
    store = tmp_path / 'store'
    for pid, size in (('okWHOLE', WHOLE), ('cuCUT', CUT), ('noSIZE', CUT)):
        write_pano(store, pid, size)
    write_pano(store, 'brBROKEN', WHOLE)
    broken = store / 'br' / 'brBROKEN.jpg'
    broken.write_bytes(broken.read_bytes()[:2000])                    # a good header, no picture

    def item(name, pid, recorded):
        it = {'pano_id': pid, 'x': 0.5, 'y': 0.5, 'fov_deg': 45, 'px': 64, 'name': name,
              'path': f'{pid[:2]}/{pid}.jpg'}
        return it if recorded == 'absent' else dict(it, recorded=recorded)
    return store, {'workers': 1, 'panos_root': str(store), 'items': [
        item('whole.jpg', 'okWHOLE', list(WHOLE)), item('cut.jpg', 'cuCUT', list(WHOLE)),
        item('cut_same_size.jpg', 'cuCUT', list(CUT)), item('no_size.jpg', 'noSIZE', 'absent'),
        item('broken.jpg', 'brBROKEN', list(WHOLE)), item('broken_cut.jpg', 'brBROKEN', list(REAL_CUT)),
        item('gone.jpg', 'goNE', list(WHOLE))]}


CROPS = ['cut_same_size.jpg', 'no_size.jpg', 'whole.jpg']
NOT_CUT = {'cut.jpg': REASON, 'broken.jpg': 'unreadable file', 'gone.jpg': 'no file',
           'broken_cut.jpg': 'not the whole panorama: the file is 8192x4096, the pano 13312x6656'}
COUNTS = '2 refused (not the whole panorama), 1 of the 3 used not checkable by size'


@pytest.mark.parametrize('draft', [None, 4096])
def test_the_crop_worker_never_cuts_a_wrong_frame(tmp_path, draft):
    """The worker as makelab2 gets it: one file, run away from the repo, in isolated mode. The
    draft decode changes im.size, so the check must read the header's."""
    import site_explorer as se
    _, job = crop_job(tmp_path)
    (tmp_path / 'job.json').write_text(json.dumps(dict(job, draft_width=draft)), encoding='utf-8')
    (tmp_path / 'crop.py').write_text(se.CROP_WORKER, encoding='utf-8')
    out = tmp_path / 'out'
    proc = subprocess.run([sys.executable, '-I', 'crop.py', 'job.json', str(out)], cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert sorted(p.name for p in out.glob('*.jpg')) == CROPS
    assert se.read_missing(out / '_missing.txt') == NOT_CUT
    assert f'cropped 3, missing 4; {COUNTS}' in proc.stderr


@pytest.mark.parametrize('draft', [None, 4096])
def test_local_crops_refuse_what_the_worker_refuses(tmp_path, capsys, draft):
    import site_explorer as se
    store, job = crop_job(tmp_path)
    out = tmp_path / 'out'
    out.mkdir()
    assert se.fetch_crops_local(dict(job, draft_width=draft), out, store) == NOT_CUT
    assert sorted(p.name for p in out.glob('*.jpg')) == CROPS
    assert COUNTS in capsys.readouterr().out
    assert se.why_counts(NOT_CUT) == '1 no file, 2 not the whole panorama, 1 unreadable file'


def test_any_decoder_error_is_an_unreadable_file_locally_too(tmp_path, monkeypatch):
    """PIL raises more than OSError on a bad file; the remote worker already survives them all."""
    import site_explorer as se
    store, job = crop_job(tmp_path)
    real = Image.open

    def broken(path, *a, **k):
        if 'noSIZE' in str(path):
            raise SyntaxError('broken header')
        return real(path, *a, **k)
    monkeypatch.setattr(Image, 'open', broken)
    out = tmp_path / 'out'
    out.mkdir()
    assert se.fetch_crops_local(job, out, store) == {**NOT_CUT, 'no_size.jpg': 'unreadable file'}


def test_the_remote_reasons_come_back_with_the_tarball(tmp_path, monkeypatch, capsys):
    """fetch_crops_remote end to end, with a helper that runs the worker here."""
    import tarfile

    import site_explorer as se
    store, job = crop_job(tmp_path)
    out, crops = tmp_path / 'remote', tmp_path / 'crops'
    crops.mkdir()

    def helper(_helper, _host, action, *args, timeout=None):
        if action == 'script':
            script = Path(args[0]).read_text(encoding='utf-8')
            for name, end in (('job.json', 'JOB_EOF'), ('crop.py', 'PY_EOF')):
                body = script.split(f"<<'{end}'\n", 1)[1].split(f'\n{end}\n', 1)[0]
                (tmp_path / name).write_text(body, encoding='utf-8')
            proc = subprocess.run([sys.executable, '-I', 'crop.py', 'job.json', str(out)],
                                  cwd=tmp_path, capture_output=True, text=True, timeout=120)
            return types.SimpleNamespace(stdout='TARBALL_READY\n', stderr=proc.stderr)
        if action == 'get':
            with tarfile.open(args[1], 'w:gz') as tf:
                tf.add(out, arcname='.')
        return types.SimpleNamespace(stdout='', stderr='')
    monkeypatch.setattr(se, 'run_helper', helper)
    assert se.fetch_crops_remote(job, crops, 'h', 'host', '/r', '/home', 60) == NOT_CUT
    assert sorted(p.name for p in crops.iterdir()) == CROPS          # and no _missing.txt left
    assert COUNTS in capsys.readouterr().out


def results_line(pano_id, size, lat=45.0):
    return json.dumps({
        'pano': {'panorama_id': pano_id, 'width': size[0], 'height': size[1], 'lat': lat, 'lng': -122.0,
                 'camera_heading': 0.0, 'camera_pitch': 0.0, 'camera_roll': 0.0, 'source': 'launch',
                 'capture_date': '2024-05', 'history': [], 'links': []},
        'detections': [{'x_normalized': 0.5, 'y_normalized': 0.62, 'confidence': 0.9}]}) + '\n'


def test_the_explorer_page_shows_no_view_of_a_cut_off_file(tmp_path, monkeypatch, capsys):
    """The recorded size travels from results.jsonl to the cutter, and the card says why."""
    import site_explorer as se
    run, panos = tmp_path / 'run', tmp_path / 'panos'
    run.mkdir()
    panos.mkdir()
    (run / 'results.jsonl').write_text(results_line('CUTPANO', WHOLE) + results_line('GOODPANO', WHOLE, 45.01)
                                       + results_line('GONEPANO', WHOLE, 45.02),
                                       encoding='utf-8')
    Image.new('L', CUT, 120).save(panos / 'CUTPANO.jpg')
    Image.new('L', WHOLE, 120).save(panos / 'GOODPANO.jpg')
    monkeypatch.setattr(sys, 'argv', ['site_explorer.py', 'x', '--run-dir', str(run), '--select', 'multiview',
                                      '--local-panos', str(panos), '--benchmark-root', str(tmp_path)])
    se.main()
    assert [p.name.split('_')[0] for p in (run / 'explorer/crops').iterdir()] == ['GOODPANO']
    said = capsys.readouterr().out
    assert '2 views without imagery (1 no file, 1 not the whole panorama)' in said
    assert '1 refused (not the whole panorama), 0 of the 1 used' in said
    page = (run / 'explorer/index.html').read_text(encoding='utf-8')
    assert REASON in page and 'not in the archive (decayed or un-archived)' in page


def test_the_cluster_review_bundle_lists_the_label_with_the_reason(tmp_path, monkeypatch, capsys):
    import export_cluster_review as ecr
    monkeypatch.setitem(sys.modules, 'inventory_clustering',
                        types.SimpleNamespace(SERVER_LABELS={'vancouver': {'labels': 'labels.geojson'}}))
    monkeypatch.setattr(ecr, 'input_paths', lambda *a: [])
    monkeypatch.setattr(ecr, 'write_report', lambda *a, **k: None)
    run, bundle, store = tmp_path / 'run', tmp_path / 'bundle', tmp_path / 'store'
    run.mkdir()
    (bundle / 'aerial').mkdir(parents=True)
    (run / 'labels.geojson').write_text('{}', encoding='utf-8')
    (bundle / 'aerial/a.jpg').write_bytes(b'x')
    (bundle / 'snapshot.json').write_text(json.dumps({
        'labels': {'sha256': ecr.sha256_file(run / 'labels.geojson')}, 'sampling': {}}), encoding='utf-8')

    def label(key, pid):
        return {'key': key, 'pano_id': pid, 'x': 0.5, 'y': 0.5, 'pano_width': WHOLE[0],
                'pano_height': WHOLE[1], 'crop': f'crops/{key}.jpg'}
    (bundle / 'corners.jsonl').write_text(json.dumps({
        'corner_id': 'c', 'aerial': {'file': 'aerial/a.jpg'},
        'labels': [label('1', 'cuCUT'), label('2', 'okWHOLE')]}) + '\n', encoding='utf-8')
    write_pano(store, 'cuCUT', CUT)
    write_pano(store, 'okWHOLE', WHOLE)
    assert ecr.main(['vancouver', '--run-dir', str(run), '--bundle', str(bundle), '--work-dir', str(tmp_path / 'w'),
                     '--skip-aerial', '--local-panos', str(store)]) == 0
    assert [p.name for p in (bundle / 'crops').iterdir()] == ['2.jpg']
    assert ecr.read_missing(bundle / 'crops_missing.csv') == {
        '1': {'key': '1', 'pano_id': 'cuCUT', 'reason': f'{REASON} in local {store}'}}
    assert '2 requested, 1 missing (1 not the whole panorama)' in capsys.readouterr().out


def test_the_corner_gallery_reports_the_view_it_could_not_cut(tmp_path, monkeypatch, capsys):
    import corner_gallery as cg
    import test_corner_gallery as tcg
    unit = 'vancouver:res:n1'
    store, bundle = tmp_path / 'store', tmp_path / 'bundle'
    write_pano(store, 'p1', CUT)
    write_pano(store, 'p2', WHOLE)
    files = {'full.jsonl': json.dumps(tcg.full_record(unit)) + '\n', 'units.csv': f'unit\n{unit}\n',
             'fa.csv': f'unit,level\n{unit},unit\n',
             'results.jsonl': results_line('p1', WHOLE, 45.59995).replace('-122.0', '-122.6')
             + results_line('p2', WHOLE, 45.59990).replace('-122.0', '-122.6')}
    lat, lng = tcg.FR.to_latlng(8, 8)
    files['inv.csv'] = f'UNITID,lat,lng,STATUS,RAMPTYPE\nCR1,{lat},{lng},Available,PERP\n'
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding='utf-8')
    cg_inputs = {n: {'path': str(tmp_path / f), 'sha256': cg.sha256_file(tmp_path / f)}
                 for n, f in (('inventory', 'inv.csv'), ('results', 'results.jsonl'))}
    (tmp_path / 'build.json').write_text(json.dumps({'inputs': cg_inputs}), encoding='utf-8')
    monkeypatch.setattr(cg, 'load_inventory', lambda p: {'CR1': [(lat, lng, 'Available')]})
    # split_figures needs pandas, which CI does not install; the build only takes two strings from it
    monkeypatch.setitem(sys.modules, 'split_figures', types.SimpleNamespace(TILE_URL='', ATTRIBUTION=''))
    cg.main(['build', '--corners-full', str(tmp_path / 'full.jsonl'), '--build-json', str(tmp_path / 'build.json'),
             '--targets', str(tmp_path / 'units.csv'), '--false-absences', str(tmp_path / 'fa.csv'),
             '--bundle', str(bundle), '--allow-population-mismatch', '--skip-aerial', '--local-panos', str(store)])
    cut = {p.name for p in (bundle / 'crops').iterdir()}
    assert cut == {'vancouver_res_n1_c0_p2.jpg', 'vancouver_res_n1_c1_p2.jpg'}
    snap = json.loads((bundle / 'snapshot.json').read_text(encoding='utf-8'))
    assert snap['crops_not_cut'] == {f'vancouver_res_n1_c{c}_p1.jpg': REASON for c in (0, 1)}
    assert REASON in (bundle / 'report.md').read_text(encoding='utf-8')
    assert '4 requested, 2 missing (2 not the whole panorama)' in capsys.readouterr().out


# ----------------------------------------------------------------------- nosidewalk_sides

def test_sides_cuts_no_crop_from_a_cut_off_file_and_sets_an_old_one_aside(tmp_path, monkeypatch, capsys):
    """An earlier run's crop of a refused file must not reach the page, but it is not deleted: the
    size could be the record's mistake. It is renamed, and named in the log."""
    import nosidewalk_sides as ns
    store, out = tmp_path / 'store', tmp_path / 'img'
    out.mkdir()
    write_pano(store, 'okWHOLE', WHOLE, grey=200)
    write_pano(store, 'cuCUT', CUT, grey=120)
    write_pano(store, 'coPY', (4096, 2048), grey=40)
    rows = [(1, 'okWHOLE', WHOLE), (2, 'cuCUT', WHOLE), (3, 'cuCUT', CUT), (4, 'cuCUT', WHOLE), (5, 'coPY', WHOLE),
            (6, 'goNE', WHOLE)]
    with open(tmp_path / 'jobs.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['label_id', 'pano_id', 'pano_x', 'pano_y', 'pano_width', 'pano_height', 'camera_heading'])
        w.writerows([i, pid, 1000, 2000, *size, 90.0] for i, pid, size in rows)
    for name in ('2_ctx.jpg', '2_strip.jpg', '6_ctx.jpg'):
        (out / name).write_bytes(b'from an earlier run')
    monkeypatch.setattr(sys, 'argv', ['nosidewalk_sides.py', 'crops', '--jobs', str(tmp_path / 'jobs.csv'),
                                      '--store', str(store), '--out', str(out)])
    ns.main()
    cut = [f'{i}_{kind}.jpg' for i in (1, 3, 5) for kind in ('ctx', 'strip')]
    aside = ['2_ctx.refused.jpg', '2_strip.refused.jpg']
    assert sorted(p.name for p in out.iterdir()) == sorted([*cut, *aside, '6_ctx.jpg'])
    assert all((out / n).read_bytes() == b'from an earlier run' for n in aside)
    said = capsys.readouterr().out
    assert said.count('WRONG FRAME') == 2 and REASON in said
    assert [line for line in said.splitlines() if line.startswith('SET ASIDE')] == [
        f'SET ASIDE 2_{k}.jpg (cut by an earlier run) -> 2_{k}.refused.jpg' for k in ('ctx', 'strip')]
    assert 'crops: 3 labels, 1 panos missing from the store, 2 old crops set aside; ' \
           'labels by their store file: 2 refused (not the whole panorama), 1 of the 3 used' in said
    # refused once more after a good cut in between: the first copy is not written over
    (out / '2_ctx.jpg').write_bytes(b'from a later run')
    ns.main()
    assert 'SET ASIDE 2_ctx.jpg (cut by an earlier run) -> 2_ctx.refused-2.jpg' in capsys.readouterr().out
    assert (out / '2_ctx.refused.jpg').read_bytes() == b'from an earlier run'
    assert (out / '2_ctx.refused-2.jpg').read_bytes() == b'from a later run'
    for i, grey in ((1, 200), (3, 120), (5, 40)):                       # each from its own pano
        with Image.open(out / f'{i}_ctx.jpg') as im:
            assert abs(im.convert('L').getpixel((5, im.height // 2)) - grey) < 5


# -------------------------------------------------------------------- harvest_review_sheet

def test_sheet_a_is_not_written_over_a_cut_off_file(tmp_path, capsys):
    import harvest_review_sheet as hrs
    store = tmp_path / 'store'
    write_pano(store, 'okWHOLE', WHOLE)
    write_pano(store, 'cuCUT', CUT)
    write_pano(store, 'coPY', (4096, 2048))
    records = tmp_path / 'records.jsonl'
    records.write_text(''.join(json.dumps({'pano_id': p, 'pano': {'width': WHOLE[0], 'height': WHOLE[1]}}) + '\n'
                               for p in ('okWHOLE', 'cuCUT', 'coPY')), encoding='utf-8')
    build = tmp_path / 'build'
    build.mkdir()
    (build / 'MANIFEST.json').write_text(json.dumps({'inputs': {'records': {'path': str(records)}}}))
    (build / 'labels.jsonl').write_text(json.dumps({
        'pano_id': 'cuCUT', 'positives': [], 'ignores': [{'card_id': 'k', 'why': 'pending_review'}]}) + '\n')
    args = ['sheet-a', '--labels-dir', str(build), '--store-dir', str(store), '--out', str(tmp_path / 'sheet')]
    for extra in ([], ['--records', str(records)]):
        with pytest.raises(SystemExit) as e:
            hrs.main(args + extra)
        assert f'cuCUT: {REASON}' in str(e.value) and '1 refused' in str(e.value)
    assert not (tmp_path / 'sheet').exists()
    sizes = hrs.recorded_sizes(records)
    assert hrs.check_store_frames(['okWHOLE', 'coPY', 'coPY'], store, sizes) == \
        'store files: 0 refused (not the whole panorama), 1 of the 2 used not checkable by size'
    with pytest.raises(SystemExit, match='not in the records file'):
        hrs.check_store_frames(['okWHOLE', 'other'], store, sizes)
    with pytest.raises(SystemExit, match='pass --records'):
        hrs.main(args + ['--records', str(tmp_path / 'nowhere.jsonl')])


# ------------------------------------------------------------------------ label_frame_beta

def test_pool_detect_never_shows_a_cut_off_file_to_the_detector(tmp_path, monkeypatch, capsys):
    """Through the command line: the sizes come from the labels each pano was listed for, a cut
    file becomes an error line, and load_pool then counts its label as not detected."""
    import label_frame_beta as lfb
    pose_cols = ['city', 'pano_id', 'jpg_present', 'jpg_width', 'jpg_height', 'npz_present', 'pitch_deg', 'roll_deg',
                 'xml_present', 'xml_pano_yaw_deg', 'xml_tilt_yaw_deg', 'xml_tilt_pitch_deg']
    pool_cols = ['label_uid', 'city', 'pano_id', 'label_type', 'pano_source', 'pano_x', 'pano_y', 'pano_width',
                 'pano_height', 'era']
    ids = ('coPY', 'cuCUT', 'keEPT', 'okWHOLE')

    def write(path, cols, rows):
        with gzip.open(path, 'wt', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, cols, restval='')
            w.writeheader()
            w.writerows(rows)
    pose, pool = tmp_path / 'pose.csv.gz', tmp_path / 'pool.csv.gz'
    size = {'width': WHOLE[0], 'height': WHOLE[1]}
    write(pose, pose_cols, [dict(city='c', pano_id=p, jpg_present='1', npz_present='1', pitch_deg='1', roll_deg='1',
                                 xml_present='0', **{f'jpg_{k}': v for k, v in size.items()}) for p in ids])
    write(pool, pool_cols, [dict(label_uid=f'c:{i}', city='c', pano_id=p, label_type='CurbRamp', pano_source='gsv',
                                 pano_x=1, pano_y=1, era='mid', **{f'pano_{k}': v for k, v in size.items()})
                            for i, p in enumerate(ids)])
    for pid, s in (('okWHOLE', WHOLE), ('cuCUT', CUT), ('coPY', (4096, 2048)), ('keEPT', WHOLE)):   # changed since the scan
        write_pano(tmp_path / 'store', pid, s, city='c')
    seen = []

    class Detector:
        provenance = {}

        def detect(self, image):
            seen.append(image.size)
            return [(0.5, 0.6, 0.9)]

        def close(self):
            pass
    monkeypatch.setitem(sys.modules, 'detectors.curb_ramp', types.SimpleNamespace(CurbRampDetector=Detector))
    ids_path, out = tmp_path / 'ids.txt', tmp_path / 'dets.jsonl'
    inputs = ['--pool', str(pool), '--pose', str(pose)]
    lfb.main(['pool-ids', *inputs, '--out', str(ids_path)])
    detect = ['pool-detect', *inputs, '--ids', str(ids_path), '--store', str(tmp_path / 'store'), '--out', str(out)]
    lfb.main(detect)
    assert len(seen) == 3                                    # not the cut one
    assert '4 written, 1 errors' in (said := capsys.readouterr().out)
    assert '1 refused (not the whole panorama), 1 of the 3 used not checkable by size' in said
    lines = {r['pano_id']: r for r in map(json.loads, out.read_text(encoding='utf-8').splitlines())}
    cut = lines['cuCUT']
    assert 'detections' not in cut and cut['frame'] == 'wrong_frame' and REASON in cut['error']
    assert lines['coPY']['frame'] == 'unverified' and 'frame' not in lines['okWHOLE']
    # a line from before the check, and one that never decoded: a resume tries both again once
    # the store is repaired, keeps the rest, and its closing count covers the whole file
    old = {'city': 'c', 'pano_id': 'cuCUT', 'native_w': CUT[0], 'native_h': CUT[1], 'detections': [[0.1, 0.1, 0.9]]}
    lines['okWHOLE'] = {'city': 'c', 'pano_id': 'okWHOLE', 'error': 'OSError: truncated', 'native_w': WHOLE[0],
                        'native_h': WHOLE[1]}
    out.write_text(''.join(json.dumps(r) + '\n' for r in (lines['coPY'], old, lines['okWHOLE'])), encoding='utf-8')
    write_pano(tmp_path / 'store', 'cuCUT', WHOLE, city='c')
    kept = {'city': 'c', 'pano_id': 'keEPT', 'native_w': WHOLE[0], 'native_h': WHOLE[1], 'detections': []}
    with open(out, 'a', encoding='utf-8') as f:
        f.write(json.dumps(kept) + '\n')
    broken = tmp_path / 'store/c/ok/okWHOLE.jpg'
    broken.write_bytes(broken.read_bytes()[:2000])                     # passes the size check, cannot be decoded
    seen.clear()
    lfb.main(detect)
    said = capsys.readouterr().out
    assert '2 done, 2 to do' in said and '2 written, 1 errors' in said and len(seen) == 1
    assert '0 refused (not the whole panorama), 1 of the 3 used not checkable by size' in said
    redone = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert sorted(r['pano_id'] for r in redone) == list(ids)             # one line per pano
    assert [r for r in redone if r['pano_id'] in ('coPY', 'keEPT')] == [lines['coPY'], kept]     # as they were
    dropped = tmp_path / 'dets.jsonl.dropped'                          # what the resume took out is not lost
    assert [json.loads(line) for line in dropped.read_text(encoding='utf-8').splitlines()] == [old, lines['okWHOLE']]
    assert '2 lines to try again, copied to dets.jsonl.dropped' in said
    write_pano(tmp_path / 'store', 'okWHOLE', WHOLE, city='c')
    lfb.main(detect)
    assert len(dropped.read_text(encoding='utf-8').splitlines()) == 3                    # added to, not replaced
    lines = {r['pano_id']: r for r in map(json.loads, out.read_text(encoding='utf-8').splitlines())}
    # a finished output under the wrong label type: refused, although nothing is left to do, and
    # before the rewrite that would take this error line out
    with open(out, 'a', encoding='utf-8') as f:
        f.write(json.dumps({'city': 'c', 'pano_id': 'cuCUT', 'error': 'OSError: truncated'}) + '\n')
    before = out.read_bytes()
    with pytest.raises(SystemExit, match='4 of the 4 panos have no recorded size'):
        lfb.main([*detect, '--label-type', 'Crosswalk'])
    assert out.read_bytes() == before
    out.write_bytes(before + b'{"city": "c", "pano_id": "unLISTED", "detections": []}\n')      # nor another pool's line
    with pytest.raises(SystemExit, match='1 of the 5 panos have no recorded size'):
        lfb.main(detect)
    seen.clear()
    # load_pool refuses a detections line made on another size than the scan's
    out.write_text(json.dumps(lines['okWHOLE']) + '\n' + json.dumps(cut) + '\n', encoding='utf-8')
    labels, _, counts = lfb.load_pool(pool, pose, out, 'CurbRamp')
    assert [lab.uid for lab in labels] == ['c:3'] and counts['not_detected'] == 3
    # ids that are not the pool's stop before the detector is loaded
    ids_path.write_text('c\tother\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='1 of the 1 panos have no recorded size'):
        lfb.main([*detect[:-1], str(tmp_path / 'other.jsonl')])
    assert not seen


def test_the_beta_report_says_what_its_meta_file_says():
    """report.md is generated: a note added to it alone would be lost at the next run."""
    import label_frame_beta as lfb
    run = REPO / 'runs/_pooled/label_frame_beta'
    lines = lfb.provenance_lines(run / 'pool_detections.jsonl', run / 'pool_ids.txt')
    report = (run / 'report.md').read_text(encoding='utf-8')
    assert any('refuses to run' in line for line in lines) and all(line in report for line in lines)


def test_the_superseded_pool_runner_refuses_to_run(tmp_path):
    proc = subprocess.run([sys.executable, str(REPO / 'runs/_pooled/label_frame_beta/pool_detect.py'), 'a', 'b'],
                          cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 1 and 'label_frame_beta.py pool-detect' in proc.stderr
    assert not list(tmp_path.iterdir())
