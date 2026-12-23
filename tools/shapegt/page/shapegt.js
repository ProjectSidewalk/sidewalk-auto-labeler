/**
 * Shape ground-truth tool, design v2 (issue 252): draw shapes on a 360 panorama, one label type per config entry.
 *
 * The first half is pure functions (geometry ported from the first outline page, where it was checked against
 * Pannellum; state, storage, export). shapegtMount(cfg) is the page.
 *
 * Geometry: a vertex is [x, y] in fractions of the 2:1 image, x = ((yaw + 180) / 360) mod 1, y = (90 - pitch) / 180.
 * Stored x is unwrapped (continuous along the shape, first vertex in [0, 1)), so a shape over the 360 seam runs past
 * 1 or below 0. Edges are great-circle arcs: what a straight edge on the road is, and what a straight line in the
 * viewer is.
 *
 * @example
 *   shapegtMount(Object.assign({}, window.SHAPEGT_SHEET, {labelTypes: window.SHAPEGT_TYPES}));
 */
'use strict';

const SG_VERSION = 'shapegt/2.0.0-prototype';
const SG_RAD = Math.PI / 180;
const SG_OPENING = {pitch: -12, yaw: 0, hfov: 100};
const SG_MIN_HFOV = 15, SG_MAX_HFOV = 120;
const SG_HIT_PX = 11;         // how near a press must be to a corner
const SG_CLICK_PX = 5;        // a press that moves further than this is a drag (a look, or a corner move), never a click
const SG_NEAR = 0.03;         // clip plane in front of the camera
const SG_STORE = 'shapegt2';  // localStorage prefix: nothing shared with the first page ('outlinegt:')

// ------------------------------------------------------------------------------------------- geometry
function sgWrap(x) { const r = x - Math.floor(x); return r >= 1 ? 0 : r; }
function sgStep(prev, x) { return x + Math.round(prev - x); }
function sgRound(v, dp) { const k = 10 ** dp; return Math.round(v * k) / k; }

/** Viewer (pitch, yaw) in degrees -> [x, y], x in [0, 1). */
function sgToXY(pitch, yaw) {
  let x = sgRound(sgWrap((yaw + 180) / 360), 6);
  if (x >= 1) x = 0;
  return [x, sgRound(Math.min(1, Math.max(0, (90 - pitch) / 180)), 6)];
}
/** [x, y] (x may be unwrapped) -> {pitch, yaw}, yaw in [-180, 180). */
function sgFromXY(x, y) { return {pitch: 90 - y * 180, yaw: sgWrap(x) * 360 - 180}; }

/** The vertices with x made continuous (each step the short way round), first vertex in [0, 1). */
function sgUnwrap(vertices) {
  const out = [];
  for (const [x, y] of vertices) {
    const w = sgWrap(x);
    out.push([sgRound(out.length ? sgStep(out[out.length - 1][0], w) : w, 6), y]);
  }
  return out;
}
function sgVec(p) {
  const lon = (p[0] - 0.5) * 2 * Math.PI, lat = (0.5 - p[1]) * Math.PI, c = Math.cos(lat);
  return [c * Math.sin(lon), Math.sin(lat), c * Math.cos(lon)];
}
function sgDot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function sgCross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function sgAngle(a, b) { const n = sgCross(a, b); return Math.atan2(Math.sqrt(sgDot(n, n)), sgDot(a, b)); }
function sgVecXY(v) {
  const n = Math.sqrt(sgDot(v, v));
  return [sgWrap(Math.atan2(v[0], v[2]) / (2 * Math.PI) + 0.5), 0.5 - Math.asin(Math.max(-1, Math.min(1, v[1] / n))) / Math.PI];
}

/** The shape as unwrapped points at most maxStepDeg apart along its great-circle edges (closed: back to the start). */
function sgDensify(vertices, closed = true, maxStepDeg = 1) {
  const ring = sgUnwrap(vertices), out = [ring[0]];
  const edges = closed ? ring.length : ring.length - 1;
  for (let i = 0; i < edges; i++) {
    const a = ring[i], b = ring[(i + 1) % ring.length];
    const va = sgVec(a), vb = sgVec(b), w = sgAngle(va, vb);
    const n = Math.max(1, Math.ceil(w / SG_RAD / maxStepDeg - 1e-9));
    for (let k = 1; k < n; k++) {
      const s = Math.sin(w * (n - k) / n), t = Math.sin(w * k / n);
      const p = sgVecXY([0, 1, 2].map((c) => s * va[c] + t * vb[c]));
      out.push([sgStep(out[out.length - 1][0], p[0]), p[1]]);
    }
    out.push([sgStep(out[out.length - 1][0], b[0]), b[1]]);
  }
  return out;
}
/** The point halfway along the great-circle edge a -> b, x stepped from a. */
function sgMid(a, b) {
  const va = sgVec(a), vb = sgVec(b), p = sgVecXY([0, 1, 2].map((c) => va[c] + vb[c]));
  return [sgStep(a[0], p[0]), p[1]];
}
/** Whether two edges of the closed ring that share no vertex cross. */
function sgSelfIntersects(vertices) {
  const vs = vertices.map(sgVec), n = vs.length;
  for (let i = 0; i < n; i++) {
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      const a = vs[i], b = vs[(i + 1) % n], c = vs[j], d = vs[(j + 1) % n];
      const m = sgCross(a, b), k = sgCross(c, d);
      if (sgDot(m, c) * sgDot(m, d) < 0 && sgDot(k, a) * sgDot(k, b) < 0) {
        const p = sgCross(m, k);
        if ((sgDot(p, a) + sgDot(p, b)) * (sgDot(p, c) + sgDot(p, d)) > 0) return true;
      }
    }
  }
  return false;
}
/** {c, r, up}: the plane tangent at the vertices' centroid. */
function sgTangent(vertices) {
  let c = [0, 0, 0];
  for (const v of vertices.map(sgVec)) c = c.map((s, i) => s + v[i]);
  const n = Math.sqrt(sgDot(c, c)) || 1;
  c = c.map((s) => s / n);
  let r = sgCross([0, 1, 0], c);
  const rn = Math.sqrt(sgDot(r, r));
  r = rn > 1e-9 ? r.map((s) => s / rn) : [1, 0, 0];
  return {c, r, up: sgCross(c, r)};
}
/** The same vertices in angular order about their centroid, starting from the first. */
function sgReorderConvex(vertices) {
  const f = sgTangent(vertices), tau = 2 * Math.PI;
  const angle = (v) => Math.atan2(sgDot(sgVec(v), f.up), sgDot(sgVec(v), f.r));
  const a0 = angle(vertices[0]);
  const turn = (v) => (((a0 - angle(v)) % tau) + tau) % tau;
  return sgUnwrap([vertices[0]].concat(vertices.slice(1).sort((a, b) => turn(a) - turn(b))));
}
/** The view that shows the vertices at about a third of its width: {pitch, yaw, hfov}. */
function sgFitView(vertices, aspect) {
  const f = sgTangent(vertices);
  let half = 0;
  for (const v of vertices.map(sgVec)) {
    const z = Math.max(sgDot(v, f.c), 0.05);
    half = Math.max(half, Math.abs(sgDot(v, f.r)) / z, Math.abs(sgDot(v, f.up)) / z * aspect);
  }
  const at = sgVecXY(f.c), look = sgFromXY(at[0], at[1]);
  return {pitch: look.pitch, yaw: look.yaw, hfov: Math.min(SG_OPENING.hfov, Math.max(40, 2 * Math.atan(2.5 * half) / SG_RAD))};
}

/** Camera-space [X right, Y up, Z forward] of a pano point for a view {pitch, yaw}. */
function sgCam(x, y, view) {
  const p = sgFromXY(x, y);
  const ps = Math.sin(p.pitch * SG_RAD), pc = Math.cos(p.pitch * SG_RAD);
  const vs = Math.sin(view.pitch * SG_RAD), vc = Math.cos(view.pitch * SG_RAD);
  const d = (p.yaw - view.yaw) * SG_RAD;
  return [pc * Math.sin(d), ps * vc - pc * Math.cos(d) * vs, ps * vs + pc * Math.cos(d) * vc];
}
function sgFocal(view) { return view.width / Math.tan(view.hfov * SG_RAD / 2) / 2; }
function sgScreenOf(c, view) {
  const f = sgFocal(view);
  return [view.width / 2 + f * c[0] / c[2], view.height / 2 - f * c[1] / c[2]];
}
/** Screen [x, y] in CSS px of a pano point, or null when it is behind the camera. */
function sgProject(x, y, view) {
  const c = sgCam(x, y, view);
  return c[2] > SG_NEAR ? sgScreenOf(c, view) : null;
}
/** Screen px -> [x, y] on the pano (x in [0, 1)). The inverse of sgProject. */
function sgUnproject(sx, sy, view) {
  const f = sgFocal(view), X = (sx - view.width / 2) / f, Y = -(sy - view.height / 2) / f;
  const vy = view.yaw * SG_RAD, vp = view.pitch * SG_RAD;
  const fw = [Math.cos(vp) * Math.sin(vy), Math.sin(vp), Math.cos(vp) * Math.cos(vy)];
  const rt = [Math.cos(vy), 0, -Math.sin(vy)];
  const up = [-Math.sin(vp) * Math.sin(vy), Math.cos(vp), -Math.sin(vp) * Math.cos(vy)];
  const w = [0, 1, 2].map((i) => X * rt[i] + Y * up[i] + fw[i]);
  const n = Math.sqrt(sgDot(w, w));
  return sgToXY(Math.asin(w[1] / n) / SG_RAD, Math.atan2(w[0], w[2]) / SG_RAD);
}
/**
 * The shape on screen: a list of paths, each a list of [x, y] px. A closed shape is clipped to what lies in front of
 * the camera and comes back as at most one path (to fill); an open one as its visible runs.
 */
function sgScreenPaths(vertices, closed, view) {
  const pts = sgDensify(vertices, closed).map((q) => sgCam(q[0], q[1], view));
  const cut = (a, b) => { const t = (SG_NEAR - a[2]) / (b[2] - a[2]); return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), SG_NEAR]; };
  if (closed) {
    pts.pop();
    const out = [];
    pts.forEach((a, i) => {
      const b = pts[(i + 1) % pts.length], ain = a[2] >= SG_NEAR, bin = b[2] >= SG_NEAR;
      if (ain) out.push(a);
      if (ain !== bin) out.push(cut(a, b));
    });
    return out.length >= 3 ? [out.map((c) => sgScreenOf(c, view))] : [];
  }
  const runs = [];
  let run = [];
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i], ain = a[2] >= SG_NEAR;
    if (ain) run.push(a);
    const b = pts[i + 1];
    if (b && ain !== (b[2] >= SG_NEAR)) {
      run.push(cut(a, b));
      if (ain) { runs.push(run); run = []; }
    }
  }
  if (run.length) runs.push(run);
  return runs.filter((r) => r.length >= (pts.length === 1 ? 1 : 2)).map((r) => r.map((c) => sgScreenOf(c, view)));
}
function sgInside2D(poly, x, y) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [x1, y1] = poly[i], [x2, y2] = poly[j];
    if ((y1 > y) !== (y2 > y) && x < x1 + (y - y1) * (x2 - x1) / (y2 - y1)) inside = !inside;
  }
  return inside;
}
function sgSegDist(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], l = dx * dx + dy * dy;
  const t = l ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l)) : 0;
  return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
}
/** Whether every part of the shape is nearer the horizon than gateDeg below it: too far to be in scope. */
function sgBeyondGate(vertices, closed, gateDeg) {
  const gate = 0.5 + gateDeg / 180;
  return Math.max(...sgDensify(vertices, closed).map((q) => q[1])) < gate;
}

// ------------------------------------------------------------------------------------------- state
function sgClone(v) { return JSON.parse(JSON.stringify(v)); }
function sgInitPano() {
  return {opened_at: null, visits: 0, active_ms: 0, done: false, done_at_ms: null, note: '', shapes: [], draft: null,
          next_id: 1, updated_at: 0};
}
function sgInitState() { return {panos: {}, summary: ''}; }
function sgStateOf(v) {
  if (!v || typeof v !== 'object' || !v.panos || typeof v.panos !== 'object') throw new Error('not a saved state');
  const s = sgInitState();
  for (const [id, p] of Object.entries(v.panos)) s.panos[id] = Object.assign(sgInitPano(), p);
  s.summary = v.summary || '';
  s.summary_at = v.summary_at || 0;
  return s;
}
function sgKey(cfg) { return `${SG_STORE}:${cfg.sheet}:${cfg.itemsSha}`; }
/** What a panorama's record says: 'unvisited' | 'in_progress' | 'none' | 'outlined'. 'none' is an answer. */
function sgAnswer(p) {
  if (!p || !p.visits) return 'unvisited';
  if (!p.done) return 'in_progress';
  return p.shapes.length ? 'outlined' : 'none';
}
/** Takes from `theirs` every panorama saved later than ours; returns the ids taken. */
function sgMerge(mine, theirs) {
  const taken = [];
  for (const [id, p] of Object.entries(theirs.panos)) {
    const m = mine.panos[id];
    if (!m || (p.updated_at || 0) > (m.updated_at || 0)) { mine.panos[id] = p; taken.push(id); }
  }
  if ((theirs.summary_at || 0) > (mine.summary_at || 0)) { mine.summary = theirs.summary; mine.summary_at = theirs.summary_at; }
  return taken;
}

/** The export: outline_gt/1 with the additions listed in DESIGN.md. */
function sgExport(state, cfg, now) {
  const types = new Map(cfg.labelTypes.map((t) => [t.id, t])), primary = cfg.labelTypes[0];
  const panos = {};
  let nDone = 0;
  for (const cp of cfg.panos) {
    const p = state.panos[cp.id] || sgInitPano();
    if (p.done) nDone += 1;
    const rec = (q) => {
      const t = types.get(q.type), closed = t.geometry === 'polygon';
      return {id: q.id, label_type: q.type, geometry: t.geometry, vertices: q.vertices, origin: 'drawn', proposal_id: null,
              replaces: [], seed: null, flags: q.flags, attributes: q.values, note: q.note, reordered: q.reordered,
              self_intersects: closed && q.vertices.length > 3 && sgSelfIntersects(q.vertices),
              beyond_gate: sgBeyondGate(q.vertices, closed, cfg.rangeGateDeg),
              t_start_ms: q.t_start_ms, t_first_ms: q.t_first_ms, t_closed_ms: q.t_closed_ms, t_last_ms: q.t_last_ms,
              active_ms: q.active_ms, attr_ms: q.attr_ms, n_edits: q.n_edits, rubric_sha256: cfg.rubricSha, proposals_sha256: null};
    };
    const polygons = p.shapes.filter((q) => q.type === primary.id).map(rec);
    let answer = sgAnswer(p);                 // 'only_far': something was drawn, all of it beyond the gate. Not 'none'.
    if (answer === 'outlined') answer = !polygons.length ? 'none' : polygons.every((g) => g.beyond_gate) ? 'only_far' : 'outlined';
    const e = {
      source: cp.source, image_sha256: cp.image_sha256, width: cp.width, height: cp.height, mode: 'cold',
      done: p.done, answer, note: p.note, exhaustive_for: p.done ? {[primary.id]: cfg.questionId} : {},
      opened_at: p.opened_at, active_ms: p.active_ms, visits: p.visits, done_at_ms: p.done_at_ms, seeds: [], proposals: [],
      polygons, other_shapes: p.shapes.filter((q) => q.type !== primary.id).map(rec),
    };
    if (p.draft) e.draft = p.draft;      // unfinished: not ground truth, kept so that loading the file loses nothing
    panos[cp.id] = e;
  }
  return sgClone({
    schema: 'outline_gt/1', tool: SG_VERSION, sheet: cfg.sheet, items_sha256_16: cfg.itemsSha, label_type: primary.id,
    question_id: cfg.questionId, rubric_text: cfg.rubricText, rubric_sha256: cfg.rubricSha, judgment_kind: 'outline',
    unit: 'polygon', key: 'pano+polygon', frame: 'equirect_norm', edge: 'great_circle',
    seam: 'vertex x is unwrapped: continuous along the ring, first vertex in [0, 1); wrap with x mod 1',
    range_gate_deg: cfg.rangeGateDeg, exhaustive_scope: cfg.scope, rater: cfg.rater,
    exported_at: new Date(now).toISOString(), n_panos: cfg.panos.length, n_done: nDone,
    complete: nDone === cfg.panos.length, shown_to_rater: [], build: Object.assign({tool: SG_VERSION}, cfg.build || {}),
    proposal_sources: [], idle_cap_ms: cfg.idleCapMs,
    label_types: cfg.labelTypes.map((t) => ({id: t.id, geometry: t.geometry, attributes: t.attributes})),
    panos, review_notes: {summary: state.summary || ''},
  });
}
/** An export back into a state. Throws when the file is for another page. */
function sgImport(o, cfg) {
  if (!o || o.schema !== 'outline_gt/1' || !String(o.tool || '').startsWith('shapegt/')) throw new Error('that file is not an export of this tool');
  if (o.sheet !== cfg.sheet || o.items_sha256_16 !== cfg.itemsSha) throw new Error('that file is for another set of panoramas');
  const state = sgInitState();
  state.summary = (o.review_notes && o.review_notes.summary) || '';
  for (const cp of cfg.panos) {
    const e = o.panos && o.panos[cp.id];
    if (!e) continue;
    const p = sgInitPano();
    for (const k of ['opened_at', 'visits', 'active_ms', 'done', 'done_at_ms', 'note']) p[k] = e[k];
    p.shapes = e.polygons.concat(e.other_shapes || []).map((q) => ({id: q.id, type: q.label_type, vertices: q.vertices,
      flags: q.flags, values: q.attributes || {}, note: q.note || '', reordered: !!q.reordered, t_start_ms: q.t_start_ms,
      t_first_ms: q.t_first_ms, t_closed_ms: q.t_closed_ms, t_last_ms: q.t_last_ms, active_ms: q.active_ms,
      attr_ms: q.attr_ms || 0, n_edits: q.n_edits}));
    p.draft = e.draft || null;
    p.next_id = 1 + Math.max(0, ...p.shapes.map((q) => +q.id.slice(1) || 0));
    state.panos[cp.id] = p;
  }
  return state;
}
function sgExportName(cfg, now) {
  const stamp = new Date(now).toISOString().replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z');
  return `${cfg.sheet}__${cfg.rater}__${stamp}.json`;
}

// ------------------------------------------------------------------------------------------------ page
function shapegtMount(cfg) {
  const $ = (id) => document.getElementById(id);
  const order = cfg.panos.map((p) => p.id);
  const types = new Map(cfg.labelTypes.map((t) => [t.id, t]));
  const still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const vEl = $('viewer'), over = $('overlay'), badges = $('badges'), menu = $('menu');
  const ov = $('ov'), ovC = $('ov-canvas'), body = document.body;
  let storage = null;
  try { storage = window.localStorage; storage.getItem('x'); } catch (e) { storage = null; }

  let state = sgInitState(), seen = null;
  let current = null;                 // pano id
  let viewer = null, ready = false, thumb = null;
  let selected = null, menuFor = null, hidden = false, ovBig = false, keyboardAim = false;
  let undo = [], redo = [];           // {id, json}: the panorama's record before the change
  let lastInput = Date.now(), dirty = true, lastViewKey = '';
  let down = null, drag = null, mouse = null, hover = null, lastCornerClick = null;

  const P = () => state.panos[current];
  const T = (id) => types.get(id);
  const closedOf = (q) => T(q.type).geometry === 'polygon';
  const shape = (id) => P().shapes.find((q) => q.id === id) || null;
  const rel = () => Date.now() - Date.parse(P().opened_at);
  const drawing = () => !!(current && P() && P().draft);
  const number = (q) => P().shapes.indexOf(q) + 1;
  const title = (q) => `${T(q.type).name} ${number(q)}`;
  const typing = (el) => el && (el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && el.type === 'text'));
  const optionOf = (o) => (typeof o === 'string' ? {id: o, label: o} : o);

  // ---- messages
  let toastTimer = 0;
  function toast(msg, isError) {
    const t = $('toast');
    t.textContent = msg;
    t.classList.toggle('err', !!isError);
    clearTimeout(toastTimer);
    if (msg && !isError) toastTimer = setTimeout(() => { t.textContent = ''; }, 4500);
  }

  // ---- storage: saved after every change; another tab's later work on a panorama is taken, never overwritten
  function catchUp() {
    if (!storage) return [];
    let raw = null;
    try { raw = storage.getItem(sgKey(cfg)); } catch (e) { return []; }
    if (raw == null || raw === seen) return [];
    seen = raw;
    try { return sgMerge(state, sgStateOf(JSON.parse(raw))); } catch (e) {
      try { storage.setItem(`${sgKey(cfg)}:unreadable-${Date.now()}`, raw); } catch (e2) { /* no room for a copy */ }
      return [];
    }
  }
  function save() {
    if (!storage) return;
    const taken = catchUp();
    try {
      seen = JSON.stringify(Object.assign({}, state, {saved_at: new Date().toISOString()}));
      storage.setItem(sgKey(cfg), seen);
    } catch (e) { toast('Saving failed (storage full or blocked). Export now and keep the file.', true); }
    if (taken.includes(current)) adopted();
  }
  function adopted() {
    undo = []; redo = []; selected = menuFor = null;
    toast('This panorama was changed in another tab. Showing that version.');
    render();
  }
  window.addEventListener('storage', (ev) => {
    if (ev.key !== sgKey(cfg)) return;
    if (catchUp().includes(current)) adopted(); else render();
  });
  window.addEventListener('focus', () => { if (current && catchUp().includes(current)) adopted(); });

  // ---- time: the gaps between inputs, each capped, go to the panorama and to the shape being made or described
  function touch() {
    const now = Date.now(), dt = Math.min(Math.max(0, now - lastInput), cfg.idleCapMs);
    lastInput = now;
    if (!current || !P() || !ready) return;
    const p = P();
    p.active_ms += dt;
    if (p.draft && p.draft.vertices.length) p.draft.active_ms += dt;
    else if (menuFor && shape(menuFor)) shape(menuFor).attr_ms += dt;
    p.updated_at = now;
  }
  let lastMove = 0;
  document.addEventListener('pointermove', () => { if (Date.now() - lastMove > 1000) { lastMove = Date.now(); touch(); } }, true);
  for (const type of ['pointerdown', 'keydown', 'wheel']) document.addEventListener(type, touch, true);
  setInterval(() => { if (current && ready && Date.now() - lastInput < 6000) save(); }, 5000);
  window.addEventListener('pagehide', () => { touch(); save(); });

  // ---- undo: one step per change, across panoramas
  function snap() { return {id: current, json: JSON.stringify(P())}; }
  function change(fn) {
    if (catchUp().includes(current)) { adopted(); return false; }
    undo.push(snap());
    if (undo.length > 300) undo.shift();
    redo = [];
    fn(P());
    P().updated_at = Date.now();
    save();
    render();
    return true;
  }
  function restore(from, to, word) {
    const s = from.pop();
    if (!s) { toast(`Nothing to ${word}.`); return; }
    const now = state.panos[s.id];
    to.push({id: s.id, json: JSON.stringify(now)});
    const back = JSON.parse(s.json);
    for (const k of ['active_ms', 'visits', 'opened_at']) back[k] = now[k];      // time is never undone
    back.updated_at = Date.now();
    state.panos[s.id] = back;
    selected = menuFor = null;
    save();
    if (s.id !== current) show(s.id); else render();
    toast(word === 'undo' ? 'Undone.' : 'Redone.');
  }
  const doUndo = () => restore(undo, redo, 'undo');
  const doRedo = () => restore(redo, undo, 'redo');

  // ---- the view
  function viewNow() {
    return {pitch: viewer.getPitch(), yaw: viewer.getYaw(), hfov: viewer.getHfov(), width: vEl.clientWidth, height: vEl.clientHeight};
  }
  function lookAt(v, instant) {
    if (!ready) return;
    viewer.lookAt(v.pitch, v.yaw, v.hfov || viewer.getHfov(), instant || still ? false : 350);
    dirty = true;
  }
  function look(dx, dy) {
    if (!ready) return;
    const v = viewNow(), k = v.hfov * 0.08;
    if (dx) viewer.setYaw(v.yaw + dx * k, false);
    if (dy) viewer.setPitch(Math.max(-89, Math.min(89, v.pitch + dy * k)), false);
    keyboardAim = true;
    dirty = true;
  }
  function zoom(k) { if (ready) { viewer.setHfov(Math.max(SG_MIN_HFOV, Math.min(SG_MAX_HFOV, viewer.getHfov() * k)), false); dirty = true; } }

  // ---- shapes: start, corner, finish, cancel, edit, delete
  function startDraw(typeId) {
    if (!ready) return;
    if (drawing()) { if (P().draft.type === typeId) cancelDraw(); else toast('Finish or cancel the shape you are drawing first.'); return; }
    setOverview(false);
    $('coach').hidden = true;
    selected = menuFor = null;
    hidden = false;
    keyboardAim = false;
    change((p) => { p.draft = {type: typeId, vertices: [], t_start_ms: rel(), t_first_ms: null, active_ms: 0}; });
    vEl.focus({preventScroll: true});
    toast('');
  }
  function addCorner(xy) {
    const t = T(P().draft.type);
    const ok = change((p) => {
      const prev = p.draft.vertices[p.draft.vertices.length - 1];
      p.draft.vertices.push([prev ? sgStep(prev[0], xy[0]) : xy[0], xy[1]]);
      if (p.draft.t_first_ms == null) p.draft.t_first_ms = rel();
    });
    if (ok && t.geometry === 'point') finishDraw();
  }
  function minPoints(t) { return {polygon: 3, polyline: 2, point: 1}[t.geometry]; }
  function finishDraw() {
    if (!drawing()) return;
    const d = P().draft, t = T(d.type), need = minPoints(t);
    if (d.vertices.length < need) {
      toast(`A ${t.name.toLowerCase()} needs at least ${need} corner${need > 1 ? 's' : ''}. ${d.vertices.length ? 'Keep clicking' : 'Click its corners'}, or Cancel.`);
      return;
    }
    let verts = sgUnwrap(d.vertices), reordered = false;
    if (t.geometry === 'polygon' && sgSelfIntersects(verts)) {
      const r = sgReorderConvex(verts);
      if (!sgSelfIntersects(r)) { verts = r; reordered = true; }
    }
    let id = null;
    const ok = change((p) => {
      id = 'g' + p.next_id++;
      p.shapes.push({id, type: d.type, vertices: verts, flags: [], values: {}, note: '', reordered, t_start_ms: d.t_start_ms,
                     t_first_ms: d.t_first_ms, t_closed_ms: rel(), t_last_ms: rel(), active_ms: d.active_ms, attr_ms: 0, n_edits: 0});
      p.draft = null;
    });
    if (!ok) return;
    openMenu(id, true);
    toast(reordered ? 'The corners were put in order so that the edges do not cross. Undo gives your order back.'
                    : `${title(shape(id))} added.`);
  }
  function cancelDraw() {
    if (!drawing()) return;
    const n = P().draft.vertices.length;
    change((p) => { p.draft = null; });
    toast(n ? 'Shape dropped. Undo brings it back.' : '');
  }
  function backCorner() {
    if (!drawing()) return;
    if (!P().draft.vertices.length) { cancelDraw(); return; }
    change((p) => { p.draft.vertices.pop(); });
  }
  function deleteShape(id) {
    const q = shape(id);
    if (!q) return;
    const name = title(q);
    selected = menuFor = null;
    change((p) => { p.shapes = p.shapes.filter((s) => s.id !== id); });
    vEl.focus({preventScroll: true});
    toast(`${name} deleted. Undo brings it back.`);
  }
  function deleteCorner(id, index) {
    const q = shape(id);
    if (!q) return;
    if (q.vertices.length <= minPoints(T(q.type))) { toast('That is the fewest corners this shape can have. Delete the shape instead.'); return; }
    change(() => { const s = shape(id); s.vertices.splice(index, 1); s.vertices = sgUnwrap(s.vertices); s.n_edits += 1; s.t_last_ms = rel(); });
  }
  function toggleFlag(id, flag) {
    change(() => { const s = shape(id); s.flags = s.flags.includes(flag) ? s.flags.filter((f) => f !== flag) : s.flags.concat([flag]); });
  }
  function setValue(id, key, value) {
    change(() => { const s = shape(id); if (s.values[key] === value) delete s.values[key]; else s.values[key] = value; });
  }

  // ---- the menu by a shape: attributes, note, delete. Never required; any other action closes it.
  function openMenu(id, focusOk) {
    menuFor = id;
    selected = id;
    render();
    if (focusOk) $('menu-ok').focus({preventScroll: true});
  }
  function closeMenu(keepSelection) {
    if (!menuFor) return;
    menuFor = null;
    if (!keepSelection) selected = null;
    const inMenu = menu.contains(document.activeElement);
    render();
    if (inMenu || document.activeElement === document.body) vEl.focus({preventScroll: true});
  }
  $('menu-ok').addEventListener('click', () => closeMenu());
  $('menu-delete').addEventListener('click', () => deleteShape(menuFor));
  $('menu-note').addEventListener('input', (ev) => {
    const s = shape(menuFor);
    if (!s) return;
    s.note = ev.target.value;
    P().updated_at = Date.now();
    save();
  });
  $('menu-note').addEventListener('keydown', (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); closeMenu(); } });
  function pill(text, key, pressedAttr, on, k, act) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'pill'; b.dataset.k = k;
    b.setAttribute(pressedAttr, String(on));
    b.append(text);
    if (key) { const e = document.createElement('kbd'); e.textContent = key; b.append(e); }
    // after a pointer click the keys go back to OK, so Enter closes the menu; from the keyboard the pill keeps focus
    b.addEventListener('click', (ev) => { act(); if (ev.detail > 0) $('menu-ok').focus({preventScroll: true}); });
    return b;
  }
  function paintMenu() {
    const q = menuFor && shape(menuFor);
    menu.hidden = !q || !!drag || hidden;
    if (!q) return;
    const t = T(q.type);
    menu.setAttribute('aria-label', `${title(q)}: optional details`);
    $('menu-icon').src = t.icon;
    $('menu-title').textContent = title(q);
    $('menu-far').hidden = !sgBeyondGate(q.vertices, closedOf(q), cfg.rangeGateDeg);
    const holder = $('menu-attrs');
    const sig = q.id + '|' + JSON.stringify([q.flags, q.values]);
    if (holder.dataset.sig !== sig) {
      const had = document.activeElement && holder.contains(document.activeElement) ? document.activeElement.dataset.k : null;
      holder.dataset.sig = sig;
      holder.textContent = '';
      const flags = t.attributes.filter((a) => a.kind === 'flag');
      if (flags.length) {
        const g = document.createElement('div');
        g.className = 'pills';
        g.setAttribute('role', 'group');
        g.setAttribute('aria-label', 'Details (optional)');
        for (const a of flags) g.append(pill(a.label, a.key, 'aria-pressed', q.flags.includes(a.id), a.id, () => toggleFlag(q.id, a.id)));
        holder.append(g);
      }
      for (const a of t.attributes.filter((x) => x.kind === 'choice')) {
        const name = document.createElement('p');
        name.className = 'attr-name'; name.id = 'attr-' + a.id; name.textContent = a.label;
        const g = document.createElement('div');
        g.className = 'pills';
        g.setAttribute('role', 'radiogroup');
        g.setAttribute('aria-labelledby', name.id);
        for (const o of a.options.map(optionOf)) {
          const b = pill(o.label, o.key, 'aria-checked', q.values[a.id] === o.id, a.id + ':' + o.id, () => setValue(q.id, a.id, o.id));
          b.setAttribute('role', 'radio');
          g.append(b);
        }
        holder.append(name, g);
      }
      if (had) { const again = [...holder.querySelectorAll('button')].find((b) => b.dataset.k === had); if (again) again.focus({preventScroll: true}); }
    }
    if (document.activeElement !== $('menu-note')) $('menu-note').value = q.note || '';
  }
  function placeMenu(v) {
    const q = menuFor && shape(menuFor);
    if (!q || menu.hidden) return;
    const pts = sgScreenPaths(q.vertices, closedOf(q), v).flat().filter((p) => p[0] > -50 && p[0] < v.width + 50 && p[1] > -50 && p[1] < v.height + 50);
    const w = menu.offsetWidth, h = menu.offsetHeight, gap = 18, m = 12;
    const clampY = (y) => Math.max(70, Math.min(v.height - h - 72, y));
    let x, y, cls = 'notail';
    if (!pts.length) { x = v.width - w - 16; y = 76; } else {
      const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
      const box = {l: Math.max(0, Math.min(...xs)), r: Math.min(v.width, Math.max(...xs)), t: Math.max(0, Math.min(...ys)), b: Math.min(v.height, Math.max(...ys))};
      const cy = (box.t + box.b) / 2;
      y = clampY(cy - h / 2);
      if (box.r + gap + w + m <= v.width) { x = box.r + gap; cls = ''; }
      else if (box.l - gap - w - m >= 0) { x = box.l - gap - w; cls = 'flip'; }
      else {                              // the shape is as wide as the view: below it if there is room, else above
        x = Math.max(352, Math.min(v.width - w - 460, (box.l + box.r) / 2 - w / 2));
        y = box.b + gap + h <= v.height - m ? box.b + gap : box.t - gap - h >= 70 ? box.t - gap - h : v.height - h - m;
      }
      menu.style.setProperty('--tail', `${Math.max(14, Math.min(h - 14, cy - y))}px`);
    }
    menu.className = 'card menu ' + cls;
    menu.style.left = `${Math.round(x)}px`;
    menu.style.top = `${Math.round(y)}px`;
  }

  // ---- pointer on the panorama. A press that stays put is a click; one that moves is a look (or a corner move).
  const local = (ev) => { const b = vEl.getBoundingClientRect(); return [ev.clientX - b.left, ev.clientY - b.top]; };
  const nearest = (p, verts, v, r) => {
    let best = -1, d = r;
    verts.forEach((q, i) => {
      const s = q && sgProject(q[0], q[1], v), e = s ? Math.hypot(p[0] - s[0], p[1] - s[1]) : Infinity;
      if (e <= d) { best = i; d = e; }
    });
    return best;
  };
  const mids = (q) => q.vertices.map((a, i) => (closedOf(q) || i < q.vertices.length - 1) ? sgMid(a, q.vertices[(i + 1) % q.vertices.length]) : null);
  /** What is under a point: a corner of the drawing; else a corner, an edge dot or the body of a finished shape. */
  function hit(p) {
    if (!ready || !P()) return null;
    const v = viewNow(), d = P().draft;
    if (d) { const i = nearest(p, d.vertices, v, SG_HIT_PX); return i >= 0 ? {kind: 'draft', index: i} : null; }
    if (hidden) return null;
    const list = P().shapes.slice().reverse().sort((a, b) => (b.id === selected) - (a.id === selected));     // selected first, then newest
    for (const q of list) {
      const i = T(q.type).geometry === 'point' ? -1 : nearest(p, q.vertices, v, SG_HIT_PX);
      if (i >= 0) return {kind: 'corner', id: q.id, index: i};
    }
    const sel = selected && shape(selected);
    if (sel && T(sel.type).geometry !== 'point') {
      const i = nearest(p, mids(sel), v, 9);
      if (i >= 0) return {kind: 'mid', id: sel.id, index: i};
    }
    for (const q of list) {
      const g = T(q.type).geometry;
      for (const path of sgScreenPaths(q.vertices, g === 'polygon', v)) {
        if (g === 'polygon' && sgInside2D(path, p[0], p[1])) return {kind: 'shape', id: q.id};
        if (g === 'point' && Math.hypot(path[0][0] - p[0], path[0][1] - p[1]) <= 12) return {kind: 'shape', id: q.id};
        for (let i = 1; i < path.length; i++) if (sgSegDist(p, path[i - 1], path[i]) <= 7) return {kind: 'shape', id: q.id};
      }
    }
    return null;
  }
  vEl.addEventListener('pointerdown', (ev) => {
    if (ev.button !== 0 || !ready) { down = null; return; }
    const p = local(ev);
    down = {x: ev.clientX, y: ev.clientY, t: Date.now(), hit: hit(p)};
    const h = down.hit;
    if (h && (h.kind === 'corner' || h.kind === 'mid' || h.kind === 'draft')) {
      drag = Object.assign({moved: false}, h);
      try { vEl.setPointerCapture(ev.pointerId); } catch (e) { /* the drag still works inside the view */ }
    }
  }, true);
  // Pannellum looks around from mousedown and touchstart, so a press on a corner has to be stopped there.
  for (const type of ['mousedown', 'touchstart']) {
    vEl.addEventListener(type, (ev) => {
      if (!drag) return;
      ev.stopPropagation();
      ev.preventDefault();
      vEl.focus({preventScroll: true});
    }, {capture: true, passive: false});
  }
  vEl.addEventListener('pointermove', (ev) => {
    mouse = local(ev);
    if (keyboardAim) { keyboardAim = false; $('reticle').hidden = true; }
    dirty = true;
    if (drag) {
      if (!drag.moved && Math.hypot(ev.clientX - down.x, ev.clientY - down.y) <= SG_CLICK_PX) return;
      const xy = sgUnproject(mouse[0], mouse[1], viewNow());
      if (!drag.moved) {                 // the first movement: one undo step for the whole drag
        drag.moved = true;
        undo.push(snap());
        redo = [];
        if (drag.kind === 'mid') { shape(drag.id).vertices.splice(drag.index + 1, 0, xy); drag.index += 1; drag.kind = 'corner'; }
        if (drag.kind !== 'draft') selected = drag.id;
        body.classList.add('dragging');
        paintMenu();
      }
      const verts = drag.kind === 'draft' ? P().draft.vertices : shape(drag.id).vertices;
      const ref = verts[drag.index - 1] || verts[drag.index + 1] || verts[drag.index];
      verts[drag.index] = [sgStep(ref[0], xy[0]), xy[1]];
      return;
    }
    if (!down) {
      const h = hit(mouse);
      hover = h;
      body.classList.toggle('hot-corner', !!h && (h.kind === 'corner' || h.kind === 'mid'));
      body.classList.toggle('hot-shape', !!h && (h.kind === 'shape' || h.kind === 'draft'));
    }
  }, true);
  vEl.addEventListener('pointerleave', () => { mouse = null; hover = null; dirty = true; });
  vEl.addEventListener('pointercancel', () => { drag = null; down = null; body.classList.remove('dragging'); dirty = true; }, true);
  vEl.addEventListener('pointerup', (ev) => {
    const was = down, g = drag;
    down = drag = null;
    if (!was) return;
    if (g && g.moved) {
      body.classList.remove('dragging');
      if (g.kind !== 'draft') {
        const s = shape(g.id);
        s.vertices = sgUnwrap(s.vertices);
        s.n_edits += 1;
        s.active_ms += Math.min(Date.now() - was.t, cfg.idleCapMs);
        s.t_last_ms = rel();
      }
      P().updated_at = Date.now();
      save();
      render();
      return;
    }
    if (Math.hypot(ev.clientX - was.x, ev.clientY - was.y) > SG_CLICK_PX) return;      // a look, not a click
    click(was.hit, local(ev));
  }, true);
  function click(h, p) {
    if (drawing()) {
      const d = P().draft, t = T(d.type), n = d.vertices.length;
      // the first corner again closes a polygon; the last corner again (a double-click) finishes any shape
      if (h && h.kind === 'draft' && ((h.index === 0 && t.geometry === 'polygon' && n >= 3) || h.index === n - 1)) { finishDraw(); return; }
      if (h && h.kind === 'draft') return;                 // a corner is there already: drag it to move it
      addCorner(sgUnproject(p[0], p[1], viewNow()));
      return;
    }
    if (h && h.kind === 'corner') {
      const twice = lastCornerClick && lastCornerClick.id === h.id && lastCornerClick.index === h.index && Date.now() - lastCornerClick.t < 450;
      lastCornerClick = {id: h.id, index: h.index, t: Date.now()};
      if (twice) { lastCornerClick = null; deleteCorner(h.id, h.index); return; }
      if (menuFor !== h.id) openMenu(h.id, false);
      return;
    }
    if (h && (h.kind === 'shape' || h.kind === 'mid')) { openMenu(h.id, false); return; }
    if (menuFor || selected) { menuFor = selected = null; render(); }
  }
  vEl.addEventListener('contextmenu', (ev) => {           // a right-click on a shape opens its menu too
    const h = hit(local(ev));
    ev.preventDefault();
    ev.stopPropagation();                                  // and the viewer's own "about" box stays away
    if (h && h.id) openMenu(h.id, false);
  }, true);

  // ---- drawing on the canvas over the viewer
  function sizeCanvas(c, w, h) {
    const r = window.devicePixelRatio || 1;
    if (c.width !== Math.round(w * r) || c.height !== Math.round(h * r)) { c.width = Math.round(w * r); c.height = Math.round(h * r); }
    if (c === over) { c.style.width = w + 'px'; c.style.height = h + 'px'; }
    const g = c.getContext('2d');
    g.setTransform(r, 0, 0, r, 0, 0);
    g.clearRect(0, 0, w, h);
    return g;
  }
  function trace(g, path, close) {
    g.beginPath();
    path.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])));
    if (close) g.closePath();
  }
  /** A line that reads on any road: a dark casing under the type's colour. */
  function strokeCased(g, colour, width, dash) {
    g.lineJoin = 'round'; g.lineCap = 'round';
    g.setLineDash(dash || []);
    g.strokeStyle = '#1B1926'; g.lineWidth = width + 2.5; g.stroke();
    g.strokeStyle = colour; g.lineWidth = width; g.stroke();
    g.setLineDash([]);
  }
  function handle(g, at, r, fill) {
    g.beginPath(); g.arc(at[0], at[1], r, 0, 2 * Math.PI);
    g.fillStyle = fill; g.fill();
    g.strokeStyle = '#1B1926'; g.lineWidth = 2; g.stroke();
  }
  function drawView(v) {
    const g = sizeCanvas(over, v.width, v.height), p = P();
    if (!p) return;
    if (!hidden) {
      for (const q of p.shapes) {
        const t = T(q.type), sel = q.id === selected, hot = !p.draft && hover && hover.id === q.id;
        if (t.geometry === 'point') {
          const at = sgProject(q.vertices[0][0], q.vertices[0][1], v);
          if (at) handle(g, at, sel ? 9 : 7, t.colour);
          continue;
        }
        for (const path of sgScreenPaths(q.vertices, t.geometry === 'polygon', v)) {
          trace(g, path, t.geometry === 'polygon');
          // the fill stays light, so what is under it shows; the selected shape has none, so its paint can be judged
          if (t.geometry === 'polygon' && !sel) { g.globalAlpha = hot ? 0.2 : 0.12; g.fillStyle = t.colour; g.fill(); g.globalAlpha = 1; }
          strokeCased(g, t.colour, sel ? 3.5 : 2.5);
        }
        if (sel || hot) {
          if (sel) for (const m of mids(q)) { const at = m && sgProject(m[0], m[1], v); if (at) handle(g, at, 4, t.colour); }
          q.vertices.forEach((c, i) => {
            const at = sgProject(c[0], c[1], v);
            if (at) handle(g, at, hover && hover.kind === 'corner' && hover.id === q.id && hover.index === i ? 8 : 6, '#fff');
          });
        }
      }
    }
    const d = p.draft;
    if (d && d.vertices.length) {
      const t = T(d.type), n = d.vertices.length;
      const aim = keyboardAim ? [v.width / 2, v.height / 2] : mouse;
      if (n > 1) for (const path of sgScreenPaths(d.vertices, false, v)) { trace(g, path, false); strokeCased(g, t.colour, 3); }
      if (aim && !drag && t.geometry !== 'point') {
        // the rubber band to the pointer and, for an area, the edge that will close it
        const here = sgUnproject(aim[0], aim[1], v), tip = [sgStep(d.vertices[n - 1][0], here[0]), here[1]];
        for (const path of sgScreenPaths([d.vertices[n - 1], tip], false, v)) { trace(g, path, false); strokeCased(g, t.colour, 2, [7, 6]); }
        if (t.geometry === 'polygon' && n >= 2) {
          g.globalAlpha = 0.6;
          for (const path of sgScreenPaths([tip, [sgStep(tip[0], d.vertices[0][0]), d.vertices[0][1]]], false, v)) { trace(g, path, false); strokeCased(g, t.colour, 1.5, [3, 7]); }
          g.globalAlpha = 1;
        }
      }
      d.vertices.forEach((c, i) => {
        const at = sgProject(c[0], c[1], v);
        if (!at) return;
        const closes = i === 0 && t.geometry === 'polygon' && n >= 3;
        const hot = hover && hover.kind === 'draft' && hover.index === i;
        handle(g, at, closes ? (hot ? 11 : 8) : 5, closes ? t.colour : '#fff');
        if (closes) { g.beginPath(); g.arc(at[0], at[1], hot ? 16 : 12.5, 0, 2 * Math.PI); g.strokeStyle = '#fff'; g.lineWidth = 2; g.stroke(); }
      });
    }
    // the numbered badges are real buttons, so shapes can be reached without a pointer
    for (const b of badges.children) {
      const q = shape(b.dataset.id);
      const c = q && sgTangent(q.vertices).c, xy = c && sgVecXY(c), at = xy && sgProject(xy[0], xy[1], v);
      const on = !!at && !hidden && at[0] > 0 && at[0] < v.width && at[1] > 0 && at[1] < v.height;
      b.style.display = on ? '' : 'none';
      if (on) { b.style.left = at[0] + 'px'; b.style.top = (at[1] + (T(q.type).geometry === 'polygon' ? 0 : -20)) + 'px'; }
    }
    placeMenu(v);
  }

  // ---- the whole panorama, bottom left: every shape and where the view is. Click: larger. Click a place: look there.
  function drawOverview(v) {
    const w = ovC.clientWidth, h = ovC.clientHeight;
    if (!w || !h) return;
    const g = sizeCanvas(ovC, w, h), p = P();
    const gi = sizeCanvas($('ov-image'), w, h);            // the photo has its own canvas, so adjusting it leaves the shapes alone
    if (thumb) gi.drawImage(thumb, 0, 0, w, h);
    if (!p) return;
    const lw = ovBig ? 2.5 : 1.5;
    const draw = (verts, closed, colour, label) => {
      const pts = sgDensify(verts, closed);
      for (const off of [-1, 0, 1]) {
        trace(g, pts.map((q) => [(q[0] + off) * w, q[1] * h]), false);
        if (closed) { g.globalAlpha = 0.3; g.fillStyle = colour; g.fill(); g.globalAlpha = 1; }
        strokeCased(g, colour, lw);
        if (!label) continue;
        const c = sgVecXY(sgTangent(verts).c), cx = (c[0] + off) * w, cy = c[1] * h - (ovBig ? 22 : 13);
        if (cx < -10 || cx > w + 10) continue;
        g.font = `800 ${ovBig ? 16 : 12}px sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle';
        g.lineWidth = 3.5; g.strokeStyle = '#1B1926'; g.strokeText(label, cx, cy);
        g.fillStyle = '#fff'; g.fillText(label, cx, cy);
      }
    };
    if (!hidden) {
      for (const q of p.shapes) {
        const t = T(q.type);
        if (t.geometry === 'point') { for (const off of [-1, 0, 1]) handle(g, [(q.vertices[0][0] + off) * w, q.vertices[0][1] * h], ovBig ? 6 : 4, t.colour); }
        else draw(q.vertices, t.geometry === 'polygon', t.colour, String(number(q)));
      }
    }
    if (p.draft && p.draft.vertices.length > 1) draw(p.draft.vertices, false, T(p.draft.type).colour, '');
    if (!v) return;
    // the edge of the interactive view, as it falls on the flat image
    const edge = [], N = 14;
    for (let i = 0; i < N; i++) edge.push([v.width * i / N, 0]);
    for (let i = 0; i < N; i++) edge.push([v.width, v.height * i / N]);
    for (let i = 0; i < N; i++) edge.push([v.width * (1 - i / N), v.height]);
    for (let i = 0; i <= N; i++) edge.push([0, v.height * (1 - i / N)]);
    const ring = edge.map((e) => sgUnproject(e[0], e[1], v));
    g.beginPath();
    ring.forEach((q, i) => {
      const prev = ring[i - 1];
      if (!prev || Math.abs(q[0] - prev[0]) > 0.5) g.moveTo(q[0] * w, q[1] * h); else g.lineTo(q[0] * w, q[1] * h);
    });
    g.lineJoin = 'round';
    g.strokeStyle = '#1B1926'; g.lineWidth = lw + 2.5; g.stroke();
    g.strokeStyle = '#fff'; g.lineWidth = lw; g.stroke();
    const c = sgToXY(v.pitch, v.yaw);
    handle(g, [c[0] * w, c[1] * h], ovBig ? 5 : 3, '#fff');
  }
  function setOverview(big) {
    if (ovBig === big) return;
    ovBig = big;
    ov.classList.toggle('big', big);
    $('ov-back').hidden = !big;
    $('ov-close').hidden = !big;
    $('ov-hint').hidden = !big;
    $('ov-toggle').setAttribute('aria-expanded', String(big));
    $('ov-toggle').setAttribute('aria-label', big ? 'Whole panorama: click a place to look there' : 'Enlarge the whole panorama');
    if (big) { closeMenu(true); $('ov-toggle').focus({preventScroll: true}); } else vEl.focus({preventScroll: true});
    dirty = true;
    setTimeout(() => { dirty = true; }, 220);
  }
  $('ov-toggle').addEventListener('click', (ev) => {
    if (!ovBig) { setOverview(true); return; }
    if (ev.detail === 0) { setOverview(false); return; }             // keyboard: Enter on the enlarged image shrinks it
    const b = ovC.getBoundingClientRect(), x = (ev.clientX - b.left) / b.width, y = (ev.clientY - b.top) / b.height;
    const at = sgFromXY(Math.max(0, Math.min(0.999999, x)), Math.max(0.03, Math.min(0.97, y)));
    setOverview(false);
    lookAt({pitch: at.pitch, yaw: at.yaw});
  });
  $('ov-close').addEventListener('click', () => setOverview(false));
  $('ov-back').addEventListener('click', () => setOverview(false));
  new ResizeObserver(() => { dirty = true; }).observe(ov);
  window.addEventListener('resize', () => { dirty = true; });

  function frame() {
    if (viewer && ready) {
      const v = viewNow(), key = `${v.pitch.toFixed(3)},${v.yaw.toFixed(3)},${v.hfov.toFixed(3)},${v.width},${v.height},${ovC.clientWidth}`;
      if (dirty || key !== lastViewKey) { lastViewKey = key; dirty = false; drawView(v); drawOverview(v); }
    }
    window.requestAnimationFrame(frame);
  }

  // ---- everything on the page that is not the canvas
  const plural = cfg.labelTypes[0].name.toLowerCase() + 's';
  function doneLabel() {
    const p = P(), n = p ? p.shapes.length : 0, last = order.indexOf(current) === order.length - 1;
    const tail = last ? '' : ' \u00b7 next';
    if (p && p.done) return last ? 'Done \u2713' : 'Done \u2713 \u00b7 next';
    return n ? `Done (${n})${tail}` : `No ${plural} nearby${tail}`;
  }
  function render() {
    const p = P();
    if (!p) return;
    const d = p.draft, i = order.indexOf(current);
    body.classList.toggle('drawing', !!d);
    for (const b of $('type-buttons').children) b.setAttribute('aria-pressed', String(!!d && d.type === b.dataset.type));
    $('b-undo').hidden = !undo.length;
    $('b-redo').hidden = !redo.length;
    $('b-hide').hidden = !p.shapes.length;
    $('b-hide').setAttribute('aria-pressed', String(hidden));
    $('b-hide').setAttribute('aria-label', hidden ? 'Show the shapes' : 'Hide the shapes');
    $('drawbar').hidden = !d;
    if (d) {
      const t = T(d.type), n = d.vertices.length, need = minPoints(t);
      $('draw-text').textContent = t.geometry === 'point' ? `${t.name}: click the place.`
        : n < need ? `${t.name}: click along its edge, adding a point wherever it bends. Drag to look around.`
        : t.geometry === 'polygon' ? `${n} corners. Click the first corner, or double-click, to finish.`
        : `${n} corners. Double-click to finish.`;
    }
    $('reticle').hidden = !(d && keyboardAim);
    $('b-prev').disabled = i === 0;
    $('b-next').disabled = i === order.length - 1;
    const nDone = order.filter((id) => state.panos[id] && state.panos[id].done).length;
    $('b-count').textContent = `${i + 1} / ${order.length}`;
    $('b-count').setAttribute('aria-label', `Panorama ${i + 1} of ${order.length}, ${nDone} done. All panoramas and notes`);
    const bd = $('b-done');
    bd.textContent = doneLabel();
    const k = document.createElement('kbd'); k.textContent = 'N'; bd.append(k);
    // badges
    const want = current + '#' + p.shapes.map((q) => q.id + '|' + number(q) + '|' + q.flags.join(',') + '|' + (q.id === selected)).join(';');
    if (badges.dataset.sig !== want) {
      const focused = document.activeElement && badges.contains(document.activeElement) ? document.activeElement.dataset.id : null;
      badges.dataset.sig = want;
      badges.textContent = '';
      for (const q of p.shapes) {
        const t = T(q.type), b = document.createElement('button');
        b.type = 'button'; b.className = 'badge'; b.dataset.id = q.id;
        b.style.setProperty('--c', t.colour);
        b.textContent = String(number(q));
        if (q.flags.length) { const s = document.createElement('small'); s.textContent = q.flags.map((f) => f.replace('partly ', '').replace('extent ', '')).join(' \u00b7 '); b.append(s); }
        b.setAttribute('aria-label', `${title(q)}${q.flags.length ? ', ' + q.flags.join(', ') : ''}. Open its details`);
        b.setAttribute('aria-pressed', String(q.id === selected));
        b.addEventListener('click', () => { if (menuFor === q.id) closeMenu(); else openMenu(q.id, true); });
        badges.append(b);
        if (focused === q.id) b.focus({preventScroll: true});
      }
    }
    paintMenu();
    paintPanel();
    dirty = true;
  }
  function paintPanel() {
    if ($('panel').hidden) return;
    const grid = $('pano-grid');
    grid.textContent = '';
    order.forEach((id, i) => {
      const p = state.panos[id], a = sgAnswer(p), n = p ? p.shapes.length : 0;
      const li = document.createElement('li'), b = document.createElement('button'), s = document.createElement('span');
      b.type = 'button';
      b.textContent = String(i + 1);
      s.textContent = a === 'outlined' ? `\u2713 ${n}` : a === 'none' ? '\u2713 0' : a === 'in_progress' ? (n ? `\u2026 ${n}` : '\u2026') : '';
      b.className = a === 'outlined' ? 'is-done' : a === 'none' ? 'is-none' : '';
      b.setAttribute('aria-label', `Panorama ${i + 1}: ` + {outlined: `done, ${n} shape${n === 1 ? '' : 's'}`, none: 'done, none here',
        in_progress: `opened, not finished, ${n} shape${n === 1 ? '' : 's'}`, unvisited: 'not opened'}[a]);
      if (id === current) b.setAttribute('aria-current', 'true');
      b.append(s);
      b.addEventListener('click', () => { togglePanel(false); show(id); });
      li.append(b);
      grid.append(li);
    });
    $('reopen-row').hidden = !P().done;
    if (document.activeElement !== $('pano-note')) $('pano-note').value = P().note || '';
    if (document.activeElement !== $('set-note')) $('set-note').value = state.summary || '';
  }
  function togglePanel(on) {
    const open = on === undefined ? $('panel').hidden : on;
    $('panel').hidden = !open;
    $('b-count').setAttribute('aria-expanded', String(open));
    if (open) { closeMenu(true); paintPanel(); const cur = $('pano-grid').querySelector('[aria-current]'); if (cur) cur.focus({preventScroll: true}); }
  }
  $('b-count').addEventListener('click', () => togglePanel());
  $('pano-note').addEventListener('input', (ev) => { P().note = ev.target.value; P().updated_at = Date.now(); save(); });
  $('set-note').addEventListener('input', (ev) => { state.summary = ev.target.value; state.summary_at = Date.now(); save(); });
  $('b-reopen').addEventListener('click', () => { change((p) => { p.done = false; p.done_at_ms = null; }); toast('Marked as not finished.'); });
  document.addEventListener('pointerdown', (ev) => {
    if (!$('panel').hidden && !ev.target.closest('#panel, #b-count')) togglePanel(false);
  }, true);

  // ---- panoramas: move, and the one action that records an answer and moves on
  function stepPano(d) {
    const next = order[order.indexOf(current) + d];
    if (next) show(next);
  }
  function doneNext() {
    if (!ready) return;
    if (drawing()) { toast('Finish or cancel the shape you are drawing first.'); return; }
    const i = order.indexOf(current), p = P(), n = p.shapes.length;
    let said = '';
    if (!p.done) {
      if (!change((q) => { q.done = true; q.done_at_ms = rel(); })) return;
      said = n ? `Panorama ${i + 1} done: ${n} shape${n === 1 ? '' : 's'}.` : `Panorama ${i + 1}: no ${plural} nearby, recorded.`;
    }
    const left = order.filter((id) => !(state.panos[id] && state.panos[id].done));
    if (i + 1 < order.length) show(order[i + 1]);
    else if (left.length) { show(left[0]); said += ` ${left.length} panorama${left.length === 1 ? ' is' : 's are'} not finished yet; here is the first.`; }
    if (said) toast(said.trim());
    if (!left.length) {
      $('allset-text').textContent = `All ${order.length} panoramas are done.`;
      $('allset').hidden = false;
      $('b-export2').focus({preventScroll: true});
    }
  }
  function doExport() {
    touch(); save();
    const doc = sgExport(state, cfg, Date.now());
    window.shapegtLastExport = doc;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 1)], {type: 'application/json'}));
    a.download = sgExportName(cfg, Date.now());
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    toast(`Exported: ${doc.n_done} of ${doc.n_panos} panoramas done. The file is in your downloads.`);
  }
  $('b-export').addEventListener('click', doExport);
  $('b-export2').addEventListener('click', doExport);
  $('b-allset-close').addEventListener('click', () => { $('allset').hidden = true; vEl.focus({preventScroll: true}); });
  $('f-import').addEventListener('change', (ev) => {
    const f = ev.target.files[0];
    ev.target.value = '';
    if (!f) return;
    f.text().then((text) => {
      const incoming = sgImport(JSON.parse(text), cfg);
      const have = Object.values(state.panos).some((p) => p.shapes.length || p.done);
      if (have && !window.confirm('Replace the work saved in this browser with the file? Export first if you are not sure.')) return;
      const now = Date.now();
      for (const p of Object.values(incoming.panos)) p.updated_at = now;
      state = incoming; state.summary_at = now;
      undo = []; redo = [];
      current = null;
      save();
      togglePanel(false);
      show(order.find((id) => !(state.panos[id] && state.panos[id].done)) || order[0]);
      toast('Loaded the export.');
    }).catch((e) => toast('Could not load that file: ' + e.message, true));
  });

  // ---- buttons
  for (const t of cfg.labelTypes) {
    const b = document.createElement('button'), img = document.createElement('img'), k = document.createElement('kbd');
    b.type = 'button'; b.className = 'chip add'; b.dataset.type = t.id;
    b.style.setProperty('--c', t.colour);
    b.setAttribute('aria-pressed', 'false');
    img.src = t.icon; img.alt = '';
    k.textContent = t.key.toUpperCase();
    b.append(img, `Add ${t.name.toLowerCase()}`, k);
    b.addEventListener('click', () => startDraw(t.id));
    $('type-buttons').append(b);
  }
  $('b-undo').addEventListener('click', doUndo);
  $('b-redo').addEventListener('click', doRedo);
  $('b-hide').addEventListener('click', toggleHidden);
  $('b-finish').addEventListener('click', finishDraw);
  $('b-cancel').addEventListener('click', cancelDraw);
  $('b-prev').addEventListener('click', () => stepPano(-1));
  $('b-next').addEventListener('click', () => stepPano(1));
  $('b-done').addEventListener('click', doneNext);
  $('b-help').addEventListener('click', () => $('help').showModal());
  $('help').addEventListener('close', () => vEl.focus({preventScroll: true}));
  for (const para of cfg.rubricText.split(/\n\s*\n/)) { const p = document.createElement('p'); p.textContent = para; $('help-rubric').append(p); }
  function toggleHidden() {
    if (!P().shapes.length) return;
    hidden = !hidden;
    if (hidden) { menuFor = selected = null; }
    render();
    toast(hidden ? 'Shapes hidden. H shows them again.' : '');
  }
  // a pointer click on a control hands the keys back to the panorama, so Enter and Space mean the shape again
  document.addEventListener('click', (ev) => {
    if (ev.detail > 0 && ev.target.closest('.corner button, .drawbar button') && !ev.target.closest('#b-count, #b-image') && $('allset').hidden && !$('help').open) {
      vEl.focus({preventScroll: true});
    }
  });

  // ---- image adjustments: the look only, never saved with the shapes. Same ranges, curve and order as Project
  // Sidewalk's PanoImageAdjustments.js: a gamma lift for shadows first, then brightness, then contrast.
  const ADJ = {shadows: [0, 100, 0], brightness: [50, 200, 100], contrast: [50, 150, 100]};     // min, max, default
  const ADJ_KEY = SG_STORE + ':image';
  const adj = {};
  let adjKept = null;
  try { adjKept = JSON.parse(storage.getItem(ADJ_KEY)); } catch (e) { /* not remembered: defaults */ }
  for (const k of Object.keys(ADJ)) {
    const v = adjKept && adjKept[k];
    adj[k] = Number.isFinite(v) && v >= ADJ[k][0] && v <= ADJ[k][1] ? v : ADJ[k][2];
    $('adj-' + k).addEventListener('input', (ev) => { adj[k] = Number(ev.target.value); applyAdjust(true); });
  }
  function applyAdjust(keep) {
    const terms = [];
    if (adj.shadows) {
      for (const f of document.querySelectorAll('#tone-curve feComponentTransfer > *')) f.setAttribute('exponent', String(1 - 0.6 * adj.shadows / 100));
      terms.push('url(#tone-curve)');
    }
    if (adj.brightness !== 100) terms.push(`brightness(${adj.brightness / 100})`);
    if (adj.contrast !== 100) terms.push(`contrast(${adj.contrast / 100})`);
    vEl.style.filter = $('ov-image').style.filter = terms.join(' ');
    for (const k of Object.keys(ADJ)) {
      $('adj-' + k).value = adj[k];
      $(`adj-${k}-out`).textContent = k === 'shadows' ? adj[k] : adj[k] + '%';
    }
    $('b-adjust-reset').disabled = !terms.length;
    $('b-image').dataset.on = String(terms.length > 0);
    $('b-image').textContent = terms.length ? 'Image: adjusted' : 'Image';
    if (keep) { try { storage.setItem(ADJ_KEY, JSON.stringify(adj)); } catch (e) { /* works for this visit */ } }
  }
  function toggleAdjust(on) {
    const open = on === undefined ? $('adjust').hidden : on;
    $('adjust').hidden = !open;
    $('b-image').setAttribute('aria-expanded', String(open));
    if (open) $('adj-shadows').focus({preventScroll: true}); else vEl.focus({preventScroll: true});
  }
  $('b-image').addEventListener('click', () => toggleAdjust());
  $('b-adjust-close').addEventListener('click', () => toggleAdjust(false));
  $('b-adjust-reset').addEventListener('click', () => { for (const k of Object.keys(ADJ)) adj[k] = ADJ[k][2]; applyAdjust(true); $('adj-shadows').focus(); });
  applyAdjust(false);

  // ---- keyboard. Every key here has a control on screen or in a menu that does the same.
  document.addEventListener('keydown', (ev) => {
    const el = ev.target, k = ev.key, low = k.length === 1 ? k.toLowerCase() : k;
    if ($('help').open) return;
    if (k === 'Escape') {
      ev.preventDefault();
      if (ovBig) setOverview(false);
      else if (el && el.closest && el.closest('#adjust')) toggleAdjust(false);
      else if (!$('panel').hidden) { togglePanel(false); $('b-count').focus({preventScroll: true}); }
      else if (!$('allset').hidden) $('b-allset-close').click();
      else if (menuFor) closeMenu();
      else if (typing(el)) { el.blur(); vEl.focus({preventScroll: true}); }
      else if (drawing()) cancelDraw();
      else if (selected) { selected = null; render(); }
      else if (!$('adjust').hidden) toggleAdjust(false);
      return;
    }
    if (typing(el)) return;
    if (el && el.type === 'range' && /^(Arrow|Home|End|Page)/.test(k)) return;      // the slider's own keys
    if ((ev.ctrlKey || ev.metaKey) && (low === 'z' || ev.code === 'KeyZ')) { ev.preventDefault(); if (ev.shiftKey) doRedo(); else doUndo(); return; }
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const onButton = el && ['BUTTON', 'A', 'SUMMARY', 'LABEL'].includes(el.tagName);
    if ((k === 'Enter' || k === ' ') && onButton) return;                 // the button's own press
    const arrows = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]};
    let used = true;
    if (arrows[k]) { look(arrows[k][0], arrows[k][1]); $('reticle').hidden = !drawing(); }
    else if (k === '+' || k === '=') zoom(1 / 1.15);
    else if (k === '-' || k === '_') zoom(1.15);
    else if (k === 'Enter') { if (drawing()) finishDraw(); else if (menuFor) closeMenu(); else used = false; }
    else if (k === ' ') {
      if (drawing()) { const v = viewNow(), c = [v.width / 2, v.height / 2]; keyboardAim = true; click(hit(c), c); } else used = false;
    } else if (k === 'Backspace' || k === 'Delete') {
      if (drawing()) backCorner(); else if (selected) deleteShape(selected); else used = false;
    } else if (low === 'z' || low === 'u') doUndo();
    else if (low === 'h') toggleHidden();
    else if (low === 'i') toggleAdjust();
    else if (low === 'm') setOverview(!ovBig);
    else if (low === 'n') doneNext();
    else if (low === 'd' || k === ']') stepPano(1);
    else if (low === 'a' || k === '[') stepPano(-1);
    else if (k === '?') $('help').showModal();
    else {
      const t = cfg.labelTypes.find((x) => x.key === low);
      const q = selected && !drawing() && shape(selected);
      const attrs = q ? T(q.type).attributes : [];
      const flag = attrs.find((a) => a.kind === 'flag' && a.key === k);
      let choice = null;
      for (const a of attrs.filter((x) => x.kind === 'choice')) for (const o of a.options.map(optionOf)) if (o.key === k) choice = [a.id, o.id];
      if (flag) { toggleFlag(q.id, flag.id); if (!menuFor) openMenu(q.id, false); }
      else if (choice) { setValue(q.id, choice[0], choice[1]); if (!menuFor) openMenu(q.id, false); }
      else if (t) startDraw(t.id);
      else used = false;
    }
    if (used) ev.preventDefault();
  });

  // ---- loading
  let pannellumP = null;
  function loadPannellum() {
    if (window.pannellum) return Promise.resolve();
    if (!pannellumP) {
      pannellumP = new Promise((resolve, reject) => {
        const css = document.createElement('link');
        // The viewer library is a local copy (lib/), so the page works with no connection.
        Object.assign(css, {rel: 'stylesheet', href: cfg.pannellum + '.css'});
        document.head.appendChild(css);
        const sc = document.createElement('script');
        sc.src = cfg.pannellum + '.js';
        sc.onload = () => (window.pannellum ? resolve() : reject(new Error('the viewer library did not start')));
        sc.onerror = () => { pannellumP = null; reject(new Error('the viewer library is missing (lib/pannellum.js)')); };
        document.head.appendChild(sc);
      });
    }
    return pannellumP;
  }
  function loadPano(id) {
    return new Promise((resolve, reject) => {
      const have = () => window.PANO && window.PANO[id];
      if (have()) { resolve(have()); return; }
      const sc = document.createElement('script');
      sc.src = `${cfg.panoDir}/${encodeURIComponent(id)}.js`;
      sc.onload = () => { sc.remove(); if (have()) resolve(have()); else reject(new Error('the panorama file is empty')); };
      sc.onerror = () => { sc.remove(); reject(new Error('the panorama file is missing')); };
      document.head.appendChild(sc);
    });
  }
  function show(id) {
    if (current && P()) { touch(); save(); }
    current = id;
    ready = false;
    window.shapegtReady = null;
    thumb = null;
    selected = menuFor = down = drag = hover = null;
    hidden = false;
    setOverview(false);
    $('allset').hidden = true;
    if (!state.panos[id]) state.panos[id] = sgInitPano();
    sizeCanvas(over, vEl.clientWidth, vEl.clientHeight);
    render();
    Promise.all([loadPannellum(), loadPano(id)]).then(([, src]) => {
      if (current !== id) return;
      if (viewer) { viewer.destroy(); viewer = null; }
      const img = new Image();
      img.onload = () => {
        if (current !== id) return;
        const c = document.createElement('canvas');
        c.width = 2048; c.height = 1024;
        c.getContext('2d').drawImage(img, 0, 0, 2048, 1024);
        thumb = c;
        dirty = true;
      };
      img.src = src;
      const v = window.pannellum.viewer('viewer', Object.assign({type: 'equirectangular', panorama: src, autoLoad: true,
        haov: 360, vaov: 180, minHfov: SG_MIN_HFOV, maxHfov: SG_MAX_HFOV, showControls: false, disableKeyboardCtrl: true,
        doubleClickZoom: false, mouseZoom: true, compass: false}, SG_OPENING));
      viewer = v;
      window.shapegtViewer = v;
      v.on('load', () => {
        if (viewer !== v) return;
        const p = P();
        if (!p.opened_at) p.opened_at = new Date().toISOString();
        p.visits += 1;
        p.updated_at = Date.now();
        lastInput = Date.now();
        ready = true;
        window.shapegtReady = id;
        save();
        if (p.draft && p.draft.vertices.length) { lookAt(sgFitView(p.draft.vertices, vEl.clientWidth / vEl.clientHeight), true); toast('A shape was in progress here. Carry on, or Cancel.'); }
        render();
        if (!document.activeElement || document.activeElement === document.body) vEl.focus({preventScroll: true});
        const next = order[order.indexOf(id) + 1];
        if (next) loadPano(next).catch(() => {});
      });
      v.on('error', (m) => { if (viewer === v) toast('Could not show this panorama: ' + m, true); });
    }).catch((e) => { if (current === id) toast('Could not show this panorama: ' + e.message, true); });
  }

  // ---- start
  if (!storage) toast('This browser will not save work on this page. Export before you close it.', true);
  catchUp();
  $('coach').hidden = Object.keys(state.panos).length > 0;
  window.shapegt = {state: () => state, export: () => sgExport(state, cfg, Date.now()), view: () => viewNow(),
                    project: (x, y) => sgProject(x, y, viewNow()), mid: sgMid, depth: () => [undo.length, redo.length], unproject: (sx, sy) => sgUnproject(sx, sy, viewNow())};
  show(order.find((id) => !(state.panos[id] && state.panos[id].done)) || order[0]);
  window.requestAnimationFrame(frame);
}

if (typeof module !== 'undefined') {
  module.exports = {sgToXY, sgFromXY, sgUnwrap, sgDensify, sgSelfIntersects, sgReorderConvex, sgProject, sgUnproject,
                    sgScreenPaths, sgBeyondGate, sgAnswer, sgMerge, sgExport, sgImport, sgInitState, sgInitPano};
}
