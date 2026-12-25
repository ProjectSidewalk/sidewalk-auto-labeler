"""scripts/duplicate_labels.py: which labels count as copies, which copy stays, and that the
scored label set and clusters lose exactly the extras (issue #255)."""
import csv
import json

import pytest

import duplicate_labels as dl


def row(label_id, x=100, votes=(), city='a', **over):
    return {'city': city, 'label_id': str(label_id), 'user_id': 'ai', 'pano_id': 'P',
            'label_type': 'CurbRamp', 'pano_x': str(x), 'pano_y': '50', 'latitude': '45.6',
            'longitude': '-122.6', 'ai_label.confidence': '0.9',
            'validations': json.dumps([{'validation': v, 'validator_type': 'Human'}
                                       for v in votes]), **over}


def triples(rows):
    return [(p['keep_label_id'], p['extra_label_id'], p['reason'])
            for p in dl.find_duplicates(rows)]


@pytest.mark.parametrize('early, late, want', [
    ((), (), (9, 10, 'earlier copy')),                       # ids compare as numbers
    ((), ('Disagree',), (10, 9, 'decided votes')),
    (('Unsure', 'Unsure'), ('Agree',), (10, 9, 'decided votes')),
    ((), ('Unsure',), (10, 9, 'any vote')),
    (('Unsure',), ('Unsure', 'Unsure'), (10, 9, 'any vote')),
    (('Agree',), ('Agree',), (9, 10, 'earlier copy')),
])
def test_keep_rule(early, late, want):
    rows = [row(10, votes=late), row(9, votes=early)]
    assert triples(rows) == [want]
    assert dl.find_duplicates(rows)[0]['extra_votes'] == len(early if want[1] == 9 else late)


def test_every_extra_of_a_triple_is_listed():
    assert [t[:2] for t in triples([row(1), row(2), row(3)])] == [(1, 2), (1, 3)]


def test_pairs_come_out_in_id_order_and_a_label_without_a_pixel_is_no_copy():
    rows = [row(7, x=5), row(8, x=5), row(1), row(2), row(3, x=''), row(4, x='')]
    assert [t[:2] for t in triples(rows)] == [(1, 2), (7, 8)]


@pytest.mark.parametrize('over', [{'x': 101}, {'pano_y': '51'}, {'pano_id': 'Q'},
                                  {'user_id': 'human'}, {'label_type': 'Crosswalk'},
                                  {'city': 'b'}])
def test_labels_at_different_spots_are_not_copies(over):
    assert triples([row(1), row(2, **over)]) == []


@pytest.mark.parametrize('col', ['latitude', 'longitude', 'ai_label.confidence'])
def test_same_spot_but_not_a_copy_stops(col):
    with pytest.raises(ValueError, match='differ'):
        dl.find_duplicates([row(1), row(2, **{col: '0.1'})])


def test_a_label_listed_twice_stops_but_one_id_in_two_cities_does_not():
    with pytest.raises(ValueError, match='listed twice'):
        dl.find_duplicates([row(1), row(1)])
    assert triples([row(1), row(1, city='b')]) == []


def test_without_extras_removes_by_city_and_id():
    rows = [row(1), row(2), row(2, x=7, city='b'), row(3, x=9)]
    pairs = dl.find_duplicates(rows)
    assert [dl.key(r) for r in dl.without_extras(rows, pairs)] == [('a', 1), ('b', 2), ('a', 3)]
    for gone in (0, 1):                          # a pair list from another pull
        with pytest.raises(ValueError, match='not in the pull'):
            dl.without_extras(rows[:gone] + rows[gone + 1:], pairs)


def test_clusters_without_drops_emptied_clusters_only():
    feats = [{'properties': {'label_ids': ids}} for ids in ([1, 5], [2], [2, 6])]
    assert [f['properties']['label_ids'] for f in dl.clusters_without(feats, {2})] == [[1, 5], [6]]


def test_score_gives_each_pass_its_own_labels_and_clusters(tmp_path, monkeypatch):
    rows = [row(1), row(2), row(3, x=9)]
    for name, rs in (('ai', rows), ('human', [row(4, user_id='h')])):
        dl.write_csv(tmp_path / f'{name}.csv', rs, list(rs[0]))
    dl.write_csv(tmp_path / 'pairs.csv', [{**p, 'city': dl.SERVER_CITY}
                                          for p in dl.find_duplicates(rows)], dl.PAIR_COLUMNS)
    (tmp_path / 'clusters.json').write_text(json.dumps(
        {'features': [{'properties': {'label_ids': ids}} for ids in ([1, 3], [2], [4])]}))
    calls = []

    def fake_score(rs, clusters, inventory, run_dir):
        calls.append(([int(r['label_id']) for r in rs],
                      [f['properties']['label_ids'] for f in clusters], inventory, run_dir))
        return [{'arm': len(calls)}]
    monkeypatch.setattr(dl, 'score_arms', fake_score)
    monkeypatch.setattr(dl, 'load_inventory', lambda path, area_dir: 'ramps')
    f = {n: str(tmp_path / n) for n in ('ai.csv', 'human.csv', 'pairs.csv', 'clusters.json',
                                        'out.csv')}
    dl.main(['score', f['ai.csv'], '--human-labels', f['human.csv'], '--pairs', f['pairs.csv'],
             '--clusters', f['clusters.json'], '--inventory', 'x', '--run-dir', 'run',
             '--out', f['out.csv']])
    assert calls == [([1, 2, 3, 4], [[1, 3], [2], [4]], 'ramps', 'run'),
                     ([1, 3, 4], [[1, 3], [4]], 'ramps', 'run')]
    with open(f['out.csv']) as out:
        assert [(r['duplicates'], r['arm']) for r in csv.DictReader(out)] == [
            ('with', '1'), ('without', '2')]


def test_a_duplicate_reads_as_a_split_until_it_is_removed(tmp_path):
    """Two panos see one ramp, and one of them was sent twice. The copies cannot share a
    cluster, so every arm splits the ramp, and none does once the extra copy is out."""
    for dep in ('pandas', 'scipy', 'haversine', 'shapely'):
        pytest.importorskip(dep)
    import geo
    import inventory_clustering as ic
    ai_user = ic.SERVER_LABELS[dl.CITY]['ai_user']
    lat0, lng0 = 45.63, -122.60
    fr = geo.LocalFrame(lat0, lng0)
    cams = {'P': (lat0, lng0, 0.0), 'Q': (*fr.to_latlng(0.0, 20.0), 180.0)}
    x, y = 0.5, 0.58                             # straight ahead, about 10 m out
    records, rows = [], []
    for i, (pano, (lat, lng, heading)) in enumerate(cams.items()):
        records.append({'pano': {'panorama_id': pano, 'lat': lat, 'lng': lng, 'width': 4000,
                                 'height': 2000, 'camera_heading': heading, 'source': 'launch',
                                 'capture_date': '2024-06'},
                        'detections': [{'x_normalized': x, 'y_normalized': y,
                                        'confidence': 0.9}]})
        spot = fr.to_latlng(0.0, 10.0 + 0.2 * i)
        rows += [row(k, x=2000, pano_id=pano, pano_y='1160', latitude=str(spot[0]),
                     longitude=str(spot[1]), user_id=ai_user,
                     region_id='1', severity='', pano_width='4000', pano_height='2000',
                     camera_heading=str(heading), pano_source='gsv', correct='',
                     image_capture_date='2024-06', time_created='2025-09-18T22:05:34Z')
                 for k in ((1, 2) if pano == 'P' else (3,))]
    (tmp_path / 'results.jsonl').write_text('\n'.join(map(json.dumps, records)) + '\n')
    clusters = [{'geometry': {'coordinates': [lng0, lat0]},
                 'properties': {'label_cluster_id': i, 'label_ids': ids}}
                for i, ids in enumerate(([1, 3], [2]))]
    ramp = [(0, *fr.to_latlng(0.0, 10.0), {}), (1, *fr.to_latlng(300.0, 0.0), {})]
    pairs = dl.find_duplicates(rows)
    assert dl.extra_keys(pairs) == {('a', 2)}

    def splits(rs, cl):
        return {(r['arm'], r['label_set'], r['placement']):
                (r['clusters'], r['pool'], r['split_r5'], r.get('near5'))
                for r in dl.score_arms(rs, cl, ramp, tmp_path, frames=(2.6,))
                if r['arm'] in ('deployed', 'ps @ 7.5 m', 'fusion_server')}

    before = splits(rows, clusters)
    after = splits(dl.without_extras(rows, pairs), dl.clusters_without(clusters, {2}))
    assert len(before) == 10 and {v[:3] for v in before.values()} == {(2, 1, 1)}
    assert {v[:3] for v in after.values()} == {(1, 1, 0)}
    assert before['fusion_server', 'all', 'server'][3] == '1.0000'

    # at a 0.5 m camera height the two views no longer meet, so each frame has its own near rate
    near = {r['frame']: (r['clusters'], r['near5']) for r in dl.score_arms(
        dl.without_extras(rows, pairs), clusters[:1], ramp, tmp_path, frames=(2.6, 0.5))
        if (r['arm'], r['label_set'], r['placement']) == ('fusion_server', 'all', 'server')}
    assert near['2.6'][0] == 1 and near['0.5'] == (2, '1.0000') and near['2.6'][1] != '1.0000'
