"""scripts/outline_page.js (issue 252): its pure functions under node. Without node these skip locally and
fail under CI. The page itself is checked in a browser before use (docs/outline-gt.md)."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'tests/data'
NODE = shutil.which('node')

SETUP = r'''
const Q = (x0, x1, y0 = .55, y1 = .6) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
const CFG = {sheet: 't', itemsSha: '0123456789abcdef', labelType: 'Crosswalk', questionId: 'crosswalk_outline_v1',
  rubricText: '**Outline** it.', rubricSha: 'r1', scope: 'within_gate', rangeGateDeg: 5.625, rater: 'jonf',
  shownToRater: ['prior_verdict', 'rule_prediction'], idleCapMs: 30000,
  build: {builder_commit: 'c', code_sha256: {'outline_page.js': 'j'}, proposals_sha256: 'p1', images_sha256: 'i', config_sha256: 'k'},
  proposalSources: [{id: 'marks', export_sha256: 'm', question: 'q'}, {id: 'vistas_grid', input_sha256: 'g'}],
  panos: [
    {id: 'a', source: 'mapillary', image_sha256: 'ia', width: 4096, height: 2048, mode: 'seeded',
     seeds: [{id: 's1', kind: 'mark', x: .42, y: .575, unsure: false}, {id: 's2', kind: 'mark', x: .6, y: .575, unsure: true}],
     proposals: [{id: 'v1', source: 'vistas_grid', seed: 's1', vertices: Q(.4, .45)}]},
    {id: 'b', source: 'mapillary', image_sha256: 'ib', width: 4096, height: 2048, mode: 'upfront', seeds: [],
     proposals: [{id: 'v9', source: 'vistas_grid', seed: null, vertices: Q(.97, 1.03)}]}]};
const T0 = Date.parse('2001-09-09T01:46:40.000Z');
/** Apply [action, ms after T0] pairs on pano a; every one must be ok unless listed in `refused`. */
function run(state, steps, id = 'a', cfg = CFG) {
  for (const [a, t] of steps) {
    const before = JSON.stringify(state), r = og.ogApply(state, {id, now: T0 + t, ...a}, cfg);
    assert.equal(JSON.stringify(state), before, 'ogApply changed its input');
    assert.ok(r.ok, `${a.type}: ${r.msg}`);
    state = r.state;
  }
  return state;
}
const refuse = (state, a, cfg = CFG) => { const r = og.ogApply(state, {id: 'a', now: T0, ...a}, cfg); assert.ok(!r.ok); assert.equal(r.state, state); return r.msg; };
const draw = (ring, t = 0, key) => ring.map(([x, y]) => [{type: 'vertex', x, y, key}, t]).concat([[{type: 'close'}, t]]);
const opened = run(og.ogInitState(), [[{type: 'open'}, 0]]);
const full = () => {
  let s = run(og.ogInitState(), [[{type: 'open'}, 0], [{type: 'tick', ms: 2000}, 0], [{type: 'shown', key: 'v1'}, 900],
    [{type: 'accept', key: 'v1', flags: ['faded']}, 5200], [{type: 'shown', key: 's2'}, 6000],
    [{type: 'vertex', x: .58, y: .55, key: 's2'}, 8000], [{type: 'vertex', x: .62, y: .55}, 9000],
    [{type: 'vertex', x: .62, y: .6}, 50000], [{type: 'close'}, 51000], [{type: 'done', done: true}, 52000],
    [{type: 'note', text: 'wet road'}, 53000], [{type: 'summary', text: 'fine'}, 53000]]);
  return run(s, [[{type: 'open'}, 100000], [{type: 'shown', key: 'v9'}, 101000], [{type: 'reject', key: 'v9'}, 103000]], 'b');
};
function fakeStorage(init) {
  const m = new Map(Object.entries(init || {}));
  return {full: false, getItem: (k) => (m.has(k) ? m.get(k) : null), dump: () => Object.fromEntries(m),
    setItem(k, v) { if (this.full) throw new Error('quota'); m.set(k, String(v)); }};
}
'''


def node(tmp_path, body):
    if NODE is None:
        if os.environ.get('CI'):
            pytest.fail('node is required under CI for the outline-page tests')
        pytest.skip('node not installed')
    p = tmp_path / 't.js'
    p.write_text(f"const og = require({str(REPO / 'scripts/outline_page.js')!r});\nconst assert = require('assert').strict;\n"
                 f"const CASES = {json.dumps(json.loads((DATA / 'outline_cases.json').read_text()))};\n"
                 f"const EXPECTED = {json.dumps(json.loads((DATA / 'outline_export_expected.json').read_text()))};\n"
                 + SETUP + body, encoding='utf-8')
    r = subprocess.run([NODE, str(p)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_geometry_meets_the_shared_cases(tmp_path):
    """The hand values test_outline_geom.py holds the Python to."""
    node(tmp_path, r'''
const close = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);
for (const c of CASES.point_in_polygon) for (const [x, y, want] of c.points) assert.equal(og.ogPointInPolygon(c.ring, x, y), want, `${c.name} ${x} ${y}`);
for (const c of CASES.unwrap) og.ogUnwrap(c.in).forEach((p, i) => { close(p[0], c.out[i][0], 1e-9, 'x'); assert.equal(p[1], c.out[i][1]); });
const m = CASES.arc_midpoint, mid = og.ogDensify(m.edge.concat([[.5, .9]])).filter((p) => Math.abs(p[0] - m.x) < .002).sort((a, b) => a[1] - b[1])[0];
close((mid[1] - .5) * 180, m.depression_deg, m.tol, 'arc');
assert.ok(!og.ogSelfIntersects(CASES.opposite_sides.ring));
assert.ok(og.ogSelfIntersects(CASES.bowtie.ring) && !og.ogSelfIntersects(CASES.bowtie.simple));
const fixed = og.ogReorderConvex(CASES.bowtie.ring);
assert.ok(!og.ogSelfIntersects(fixed));
assert.deepEqual(fixed.map(String).sort(), CASES.bowtie.ring.map(String).sort());
for (const c of CASES.project.cases) {
  const at = og.ogProject(c.pitch, c.yaw, {...c.view, width: CASES.project.width, height: CASES.project.height});
  if (c.xy === null) assert.equal(at, null);
  else { close(at[0], c.xy[0], .01, 'sx'); close(at[1], c.xy[1], .01, 'sy'); }
}
''')


def test_coordinates_and_views(tmp_path):
    node(tmp_path, r'''
assert.deepEqual(og.ogToXY(0, 0), [.5, .5]);
assert.deepEqual(og.ogToXY(-45, 180), [0, .75]);
assert.equal(og.ogToXY(0, 179.99999)[0], 0);                       // rounding up to the seam wraps
for (const [x, y] of [[.123456, .6], [.99, .51], [0, .7]]) { const c = og.ogFromXY(x, y); assert.deepEqual(og.ogToXY(c.pitch, c.yaw), [x, y]); }
assert.ok(Math.abs(og.ogFromXY(1.03, .5).yaw - og.ogFromXY(.03, .5).yaw) < 1e-9);
const f = og.ogFitView(Q(.97, 1.03), 4 / 3);                       // 21.6 deg wide on the seam: centred there
assert.ok(Math.abs(Math.abs(f.yaw) - 180) < 1e-6 && f.pitch < -9 && f.pitch > -18);
assert.ok(Math.abs(f.hfov - 2 * Math.atan(3 * Math.tan(10.8 * Math.PI / 180)) * 180 / Math.PI) < 3);
assert.equal(og.ogFitView(Q(.5, .5002, .55, .5502), 1).hfov, 15);
assert.equal(og.ogFitView(Q(.4, .6), 1).hfov, 100);
assert.ok(og.ogFitPoint(.5, .53).hfov < og.ogFitPoint(.5, .56).hfov);
''')


def test_decisions(tmp_path):
    """Accept, replace, reject, too far, withdraw, same: what each leaves on the shape, the mark and the outline."""
    node(tmp_path, r'''
const st = (s) => [s.panos.a.proposals.v1 && s.panos.a.proposals.v1.status, s.panos.a.seeds.s1 && s.panos.a.seeds.s1.status, s.panos.a.polygons.length];
let s = run(opened, [[{type: 'accept', key: 'v1'}, 1]]);
assert.equal(JSON.stringify(s.panos.a.polygons[0].vertices), JSON.stringify(CFG.panos[0].proposals[0].vertices));
assert.deepEqual(st(s), ['accepted', 'outlined', 1]);
refuse(s, {type: 'accept', key: 'v1'});                            // a second press accepts nothing more
s = run(opened, [[{type: 'replace', key: 'v1'}, 1], ...draw(Q(.39, .46), 2)]);
assert.deepEqual(st(s), ['replaced', 'outlined', 1]);
assert.deepEqual([s.panos.a.polygons[0].origin, s.panos.a.polygons[0].proposal_id, s.panos.a.polygons[0].replaces, s.panos.a.polygons[0].seed], ['drawn', null, ['v1'], 's1']);
assert.deepEqual(st(run(opened, [[{type: 'reject', key: 'v1'}, 1]])), ['rejected', 'withdrawn', 0]);
assert.deepEqual(st(run(opened, [[{type: 'toofar', key: 'v1'}, 1]])), ['too_far', 'too_far', 0]);
assert.equal(run(opened, [[{type: 'reject', key: 's2'}, 1]]).panos.a.seeds.s2.status, 'withdrawn');
assert.match(refuse(opened, {type: 'accept', key: 's2'}), /no suggested shape/);
// one crosswalk under two items: the second joins the outline and is not called "no crosswalk"
s = run(opened, [[{type: 'accept', key: 'v1'}, 1], [{type: 'same', key: 's2', polygon: 'p1'}, 2]]);
assert.deepEqual([s.panos.a.seeds.s2.status, s.panos.a.seeds.s2.polygon_id, s.panos.a.polygons[0].seed], ['outlined', 'p1', 's1']);
// deleting an outline opens everything it settled
s = run(s, [[{type: 'delete', polygon: 'p1'}, 3]]);
assert.deepEqual(og.ogUndecidedItems(CFG.panos[0], s.panos.a).map((i) => i.key), ['v1', 's2']);
assert.match(refuse(run(opened, [[{type: 'accept', key: 'v1'}, 1]]), {type: 'reopen', key: 'v1'}), /Delete its outline/);
assert.match(refuse(opened, {type: 'toofar', key: 'v1'}, {...CFG, scope: 'all_visible'}), /far crosswalks are outlined too/);
s = run(opened, [[{type: 'reject', key: 'v1'}, 1], [{type: 'reopen', key: 'v1'}, 2]]);
assert.deepEqual(st(s), ['undecided', 'undecided', 0]);
''')


def test_drawing(tmp_path):
    node(tmp_path, r'''
// clicks at a bare mark settle it when the outline holds it, and not otherwise
let s = run(opened, draw(Q(.58, .62), 1, 's2'));
assert.equal(s.panos.a.seeds.s2.polygon_id, 'p1');
s = run(opened, draw(Q(.7, .75), 1, 's2'));
assert.equal(og.ogUndecidedItems(CFG.panos[0], s.panos.a).length, 2);
assert.equal(s.panos.a.polygons[0].seed, null);
// without r, an outline never settles a suggested shape
s = run(opened, draw(Q(.4, .45), 1, 'v1'));
assert.equal(og.ogUndecidedItems(CFG.panos[0], s.panos.a).length, 2);
s = run(opened, draw([[.4, .6], [.5, .7], [.5, .6], [.4, .7]]));    // bowtie
assert.equal(s.panos.a.polygons[0].reordered, true);
assert.ok(!og.ogSelfIntersects(s.panos.a.polygons[0].vertices));
s = run(opened, draw([[.98, .55], [.02, .55], [.02, .6]]));
assert.deepEqual(s.panos.a.polygons[0].vertices.map((v) => v[0]), [.98, 1.02, 1.02]);
const two = run(opened, [[{type: 'vertex', x: .1, y: .6}, 0], [{type: 'vertex', x: .2, y: .6}, 0]]);
assert.match(refuse(two, {type: 'close'}), /three corners/);
for (const type of ['accept', 'reject', 'toofar', 'same', 'replace']) refuse(two, {type, key: 'v1', polygon: 'p1'});
assert.equal(run(two, [[{type: 'unvertex'}, 0], [{type: 'unvertex'}, 0]]).panos.a.draft, null);
// editing: a kept shape becomes `edited`, a drawn one stays `drawn`
s = run(opened, [[{type: 'accept', key: 'v1'}, 1], [{type: 'edit', polygon: 'p1', index: 0, x: .39, y: .54, ms: 700}, 9000]]);
assert.deepEqual([s.panos.a.polygons[0].origin, s.panos.a.polygons[0].n_edits, s.panos.a.polygons[0].t_last_ms, s.panos.a.polygons[0].vertices[0]], ['edited', 1, 9000, [.39, .54]]);
assert.equal(s.panos.a.proposals.v1.shape.vertices[0][0], .4);      // the shape as suggested is kept
s = run(s, [[{type: 'flag', polygon: 'p1', flag: 'extent unsure'}, 1], [{type: 'flag', polygon: 'p1', flag: 'faded'}, 1]]);
assert.deepEqual(s.panos.a.polygons[0].flags, ['faded', 'extent unsure']);
''')


def test_done_needs_every_item_decided(tmp_path):
    node(tmp_path, r'''
assert.match(refuse(opened, {type: 'done', done: true}), /2 still to decide/);
let s = run(opened, [[{type: 'accept', key: 'v1'}, 1]]);
assert.match(refuse(s, {type: 'done', done: true}), /1 still/);
s = run(s, [[{type: 'toofar', key: 's2'}, 2], [{type: 'done', done: true}, 3]]);
assert.equal(s.panos.a.done, true);
const mid = run(run(opened, [[{type: 'accept', key: 'v1'}, 1], [{type: 'toofar', key: 's2'}, 2]]), [[{type: 'vertex', x: .1, y: .6}, 3]]);
assert.match(refuse(mid, {type: 'done', done: true}), /Finish the outline first/);
assert.equal(run(s, [[{type: 'delete', polygon: 'p1'}, 4]]).panos.a.done, false);   // something is open again
assert.equal(run(s, [[{type: 'vertex', x: .1, y: .6}, 4]]).panos.a.done, false);
assert.equal(run(s, [[{type: 'note', text: 'x'}, 4], [{type: 'tick', ms: 5}, 4], [{type: 'open'}, 4]]).panos.a.done, true);
''')


def test_undo_restores_the_exact_state(tmp_path):
    node(tmp_path, r'''
const steps = [{type: 'replace', key: 'v1'}, ...draw(Q(.39, .46)).map((q) => q[0]), {type: 'edit', polygon: 'p1', index: 1, x: .47, y: .54, ms: 1},
  {type: 'flag', polygon: 'p1', flag: 'faded'}, {type: 'reject', key: 's2'}, {type: 'done', done: true}, {type: 'delete', polygon: 'p1'}];
let s = opened;
for (const a of steps) {
  const snap = og.ogSnapshot(s, 'a'), next = run(s, [[a, 10]]);
  assert.notDeepEqual(next, s);
  assert.deepEqual(og.ogRestore(next, snap), s, a.type);
  s = next;
}
// a note typed since, and the clock, survive an undo
const snap = og.ogSnapshot(opened, 'a');
const later = og.ogRestore(run(opened, [[{type: 'accept', key: 'v1'}, 1], [{type: 'note', text: 'kept'}, 2], [{type: 'tick', ms: 9}, 2]]), snap);
assert.deepEqual([later.panos.a.note, later.panos.a.active_ms, later.panos.a.polygons.length], ['kept', 9, 0]);
''')


def test_keys(tmp_path):
    """No key decides while held, while the view flies, within 400 ms of landing, or while a control has focus; a new
    press that is not taken asks for a message. Done waits only for a panorama to have been seen."""
    node(tmp_path, r'''
const key = (key, ctx = {}, ev = {}) => og.ogKeyAction({key, ...ev}, {tag: 'DIV', drawing: false, locked: false, ...ctx});
const want = {Enter: 'accept', x: 'reject', r: 'replace', t: 'toofar', s: 'same', n: 'next', c: 'close', m: 'centre', z: 'unvertex',
  u: 'undo', Escape: 'cancel', Delete: 'delete', Backspace: 'delete', ']': 'pano+', '[': 'pano-', 1: 'flag0', 2: 'flag1', 3: 'flag2'};
for (const [k, a] of Object.entries(want)) {
  assert.equal(key(k), a);
  assert.equal(key(k, {}, {repeat: true}), null, 'held ' + k);
  for (const tag of ['BUTTON', 'SUMMARY']) assert.equal(key(k, {tag}), k === 'Enter' || k === 'Escape' ? null : 'focused', tag + k);
  for (const tag of ['INPUT', 'TEXTAREA']) assert.equal(key(k, {tag}), null);
  assert.equal(key(k, {tag: 'BUTTON'}, {repeat: true}), null);
}
assert.equal(key('D', {}, {shiftKey: true}), 'done');
assert.equal(key('D', {}, {shiftKey: true, repeat: true}), null);
assert.equal(key('d'), null);
for (const k of ['Enter', 'x', 'r', 't', 's', 'n', '1']) {
  assert.equal(key(k, {locked: true}), 'wait', 'locked ' + k);
  assert.equal(key(k, {locked: true}, {repeat: true}), null);
}
assert.equal(key('D', {locked: true}, {shiftKey: true}), 'done');               // no suggestion is under this key
assert.equal(key('D', {locked: true, arriving: true}, {shiftKey: true}), 'wait');   // he has not seen this panorama yet
for (const k of ['Tab', 'ArrowDown']) assert.equal(key(k, {tag: 'BUTTON'}), null);
for (const k of ['+', '=', '-']) assert.equal(key(k, {tag: 'BUTTON'}), 'focused', k);     // only the arrows are the page's
assert.equal(key('u', {locked: true}), 'undo');
for (const k of ['Enter', 'x', 't', 'n']) assert.equal(key(k, {drawing: true}), 'drawing');
assert.equal(key('c', {drawing: true}), 'close');
assert.equal(key('z', {}, {ctrlKey: true}), 'undo');
assert.equal(key('z', {}, {metaKey: true}), 'undo');
assert.equal(key('x', {}, {metaKey: true}), null);
assert.equal(key('ArrowLeft', {}, {repeat: true}), 'left');
assert.ok(og.ogLocked({active: true, endedAt: 0}, 1e9));
assert.ok(og.ogLocked({active: false, endedAt: 1000}, 1399) && !og.ogLocked({active: false, endedAt: 1000}, 1400));
assert.ok(og.ogSpacePans({overViewer: true, tag: 'DIV'}) && !og.ogSpacePans({overViewer: true, tag: 'BUTTON'}) && !og.ogSpacePans({overViewer: false, tag: 'DIV'}));
assert.equal(og.ogActiveMs([0, 1000, 100000, 101000], 30000), 32000);
''')


def test_clicks(tmp_path):
    """A click is a corner, a choice or a pan; one that does nothing says why. Shift+click is always a corner."""
    node(tmp_path, r'''
const c = (o) => og.ogClick({ready: true, moved: 0, ms: 80, pan: false, flying: false, twice: false, shift: false, corners: 0, hit: null, ...o});
assert.deepEqual(c({}), {act: 'vertex', msg: ''});
assert.deepEqual(c({hit: 'outline'}).act, 'outline');
assert.deepEqual(c({hit: 'item'}).act, 'item');
for (const hit of ['outline', 'item', 'corner', 'first']) assert.equal(c({hit, shift: true, corners: hit === 'first' ? 3 : 0}).act, 'vertex', hit);
assert.equal(c({hit: 'first', corners: 3}).act, 'close');
assert.equal(c({twice: true, corners: 3}).act, 'close');
assert.equal(c({twice: true, shift: true, hit: 'item'}).act, 'vertex');      // "For a corner here, Shift+click", taken at once
assert.equal(c({twice: true, shift: true, corners: 1}).act, null);           // a double-click with Shift is still one corner
for (const pan of [false, true]) assert.deepEqual(c({moved: 6, pan}), {act: null, msg: ''});     // looking round shows itself
assert.deepEqual(c({twice: true, hit: 'outline'}), {act: null, msg: ''});     // the first press said what it did
for (const o of [{ready: false}, {flying: true}, {pan: true}, {ms: 900}, {twice: true, corners: 2}, {twice: true}, {hit: 'corner'}]) {
  const r = c(o);
  assert.ok(r.act === null && r.msg.length > 10, JSON.stringify(o));
}
''')


def test_an_item_out_of_view_is_not_decided(tmp_path):
    node(tmp_path, r'''
const it = og.ogItems(CFG.panos[0], opened.panos.a).find((i) => i.key === 'v1'), size = {width: 1000, height: 600};
const fit = og.ogFitView(it.vertices, 1000 / 600);
assert.equal(og.ogInView(it, {...fit, ...size}), true);
assert.equal(og.ogInView(it, {...fit, yaw: fit.yaw + 90, ...size}), false);
assert.equal(og.ogInView(it, {...fit, yaw: fit.yaw + 180, ...size}), false);
const near = {...it, vertices: Q(.4, .6, .55, .7), x: .5, y: .62};             // zoomed in on one end of a wide one
assert.equal(og.ogInView(near, {pitch: -22, yaw: -30, hfov: 20, ...size}), true);
const mark = og.ogItems(CFG.panos[0], opened.panos.a).find((i) => i.key === 's2');
assert.equal(og.ogInView(mark, {...og.ogFitPoint(mark.x, mark.y), ...size}), true);
assert.equal(og.ogInView(mark, {...fit, yaw: 170, ...size}), false);
''')


def test_export_and_import(tmp_path):
    node(tmp_path, r'''
const now = Date.parse(EXPECTED.exported_at), out = og.ogExport(full(), CFG, now);
assert.deepEqual(out, EXPECTED);
const back = og.ogImport(JSON.parse(JSON.stringify(out)), CFG);
assert.deepEqual(back.warnings, []);
assert.equal(JSON.stringify(og.ogExport(back.state, CFG, now)), JSON.stringify(out));
// a rebuilt page no longer offers the shape: what he saw comes back from the export
const gone = JSON.parse(JSON.stringify(CFG));
gone.panos[0].proposals = [];
const v1 = og.ogItems(gone.panos[0], og.ogImport(out, gone).state.panos.a).find((i) => i.key === 'v1');
assert.deepEqual([v1.status, v1.vertices], ['accepted', CFG.panos[0].proposals[0].vertices]);
// an unfinished outline travels with the export
const mid = run(full(), [[{type: 'vertex', x: .1, y: .6}, 200000]], 'b'), again = og.ogExport(mid, CFG, now);
assert.equal(JSON.stringify(og.ogExport(og.ogImport(again, CFG).state, CFG, now)), JSON.stringify(again));
assert.equal(og.ogImport(again, CFG).state.panos.b.draft.vertices.length, 1);
for (const bad of [{sheet: 'u'}, {label_type: 'NoSidewalk'}, {items_sha256_16: 'f'}, {schema: 'x'}]) assert.throws(() => og.ogImport({...out, ...bad}, CFG));
const drift = og.ogImport({...out, rubric_sha256: 'r0', build: {...out.build, proposals_sha256: 'p0'}}, CFG);
assert.equal(drift.warnings.length, 2);
assert.equal(drift.state.panos.a.polygons.length, 2);
assert.equal(og.ogExportName(CFG, now), 't__jonf__20010909T015000Z.json');
''')


def test_storage(tmp_path):
    node(tmp_path, r'''
const key = og.ogKey(CFG), now = 5;
assert.equal(key, 'outlinegt:t:0123456789abcdef');
// mid-outline and after an edit: what was saved is what loads
for (const s of [run(full(), [[{type: 'vertex', x: .1, y: .6}, 1]]), run(full(), [[{type: 'edit', polygon: 'p1', index: 2, x: .46, y: .61, ms: 5}, 1]])]) {
  const st = fakeStorage();
  assert.equal(og.ogSave(st, CFG, s, now), '');
  const got = og.ogLoad(st, CFG, now);
  assert.deepEqual(got, {state: s, msg: '', error: false, writable: true});
}
for (const raw of ['{"panos": {"a"', '7', '{"panos": 3}']) {
  const st = fakeStorage({[key]: raw}), got = og.ogLoad(st, CFG, now);
  assert.ok(got.error && got.writable);
  assert.deepEqual(st.dump(), {[key]: raw, [`${key}:corrupt-5`]: raw});
  const stuck = fakeStorage({[key]: raw});
  stuck.full = true;
  assert.equal(og.ogLoad(stuck, CFG, now).writable, false);        // no backup, so nothing may overwrite it
}
// another tab wrote since this one last read or wrote: take that work, whether or not a storage event came
{
  const st = fakeStorage(), mine = run(full(), [[{type: 'note', text: 'mine'}, 1]]), theirs = run(full(), [[{type: 'note', text: 'theirs'}, 1]]);
  og.ogSave(st, CFG, mine, now);
  const seen = st.getItem(key);
  assert.equal(og.ogNewer(st, CFG, seen, now), null);
  og.ogSave(st, CFG, theirs, now);
  const raw = st.getItem(key);
  assert.deepEqual(og.ogNewer(st, CFG, seen, now), {state: theirs, raw});
  assert.deepEqual(og.ogNewer(st, CFG, null, now), {state: theirs, raw});      // this tab opened on an empty store
  assert.equal(og.ogNewer(fakeStorage(), CFG, seen, now), null);               // cleared: this tab holds the only copy
  const bad = fakeStorage({[key]: '{'});
  assert.equal(og.ogNewer(bad, CFG, seen, now), null);
  assert.equal(bad.dump()[`${key}:corrupt-5`], '{');
}
const st = fakeStorage();
st.full = true;
assert.match(og.ogSave(st, CFG, full(), now), /export now/);
''')


def test_rebuilt_page_keeps_the_work(tmp_path):
    """A rubric or suggestion fix keeps the key; decided shapes keep the vertices he saw, and a new shape for a
    settled mark is not asked again."""
    node(tmp_path, r'''
const NEW = JSON.parse(JSON.stringify(CFG));
NEW.rubricSha = 'r2';
NEW.build.proposals_sha256 = 'p2';
NEW.panos[0].proposals = [{id: 'v1b', source: 'sam', seed: 's1', vertices: Q(.41, .44)}, {id: 'v2', source: 'sam', seed: 's2', vertices: Q(.58, .62)}];
NEW.panos[1].proposals.push({id: 'v10', source: 'sam', seed: null, vertices: Q(.2, .25)});
assert.equal(og.ogKey(NEW), og.ogKey(CFG));
const s = full(), st = fakeStorage();
og.ogSave(st, CFG, s, 1);
const got = og.ogLoad(st, NEW, 1);
assert.match(got.msg, /instructions and suggested shapes changed/);
assert.deepEqual(got.state, s);
const items = og.ogItems(NEW.panos[0], s.panos.a);
assert.deepEqual(items.map((i) => [i.key, i.status]), [['v1', 'accepted'], ['s2', 'outlined']]);
assert.deepEqual(items[0].vertices, CFG.panos[0].proposals[0].vertices);
assert.deepEqual(og.ogUndecidedItems(NEW.panos[1], s.panos.b).map((i) => i.key), ['v10']);
''')
