/**
 * Outline ground-truth page (issue 252): the rater outlines every crosswalk of a panorama, one polygon each,
 * starting from suggested shapes and from marks he made earlier. Inlined by scripts/outline_gt.py; the design
 * is docs/architecture.md "Outline pages" and the export is docs/outline-gt.md.
 *
 * The first half is pure functions (tested under node by tests/test_outline_page.py); ogMount(cfg) is the page.
 * ogApply never changes the state it is given. Geometry mirrors outline_geom.py: x unwrapped, y down, edges are
 * great-circle arcs; tests/data/outline_cases.json holds the cases both must meet.
 *
 * ogToXY, ogFromXY and the pan-while-Space, click-versus-drag and double-click guards come from the issue 244
 * exhaustive-pass page (eval_exh_page.js: exToXY, exFromXY, exSpacePans). ogProject is Pannellum 2.5.7's
 * renderHotSpot (MIT) without the hotspot's own size.
 *
 * Storage: localStorage['outlinegt:<sheet>:<itemsSha>'] = JSON of the state (ogInitState) + saved_at.
 *
 * Usage (node):
 *   const og = require('./outline_page.js');
 *   og.ogToXY(0, 0);    // [0.5, 0.5]
 */
'use strict';

const OG_EDGE_TOL_DEG = 1e-3;
const OG_FLAGS = ['faded', 'partly hidden', 'extent unsure'];     // keys 1, 2, 3
const OG_INPUT_LOCK_MS = 400;     // deciding keys and buttons stay off this long after a flight ends
const OG_FLIGHT_MS = 300;
const OG_UNDO_MAX = 50;
const OG_HIT_PX = 8;
const OG_LOADING = 'Still opening this panorama, so that was not counted.';
const OG_WAIT = 'Not counted: the view was still moving. Press it again.';
const OG_BUSY = 'Finish the outline first (c closes it, Esc drops it).';
const OG_OPENING = {pitch: -10, yaw: 0, hfov: 100};
const OG_MIN_HFOV = 15;
const OG_CAMERA_HEIGHT_M = 2.6;   // only to pick a zoom for a mark that has no shape
const OG_RAD = Math.PI / 180;

// ------------------------------------------------------------------------------------------- geometry
/** Pannellum (pitch, yaw) in degrees -> pano fractions [x, y], x in [0, 1). */
function ogToXY(pitch, yaw) {
  let x = ((yaw + 180) / 360) % 1;
  if (x < 0) x += 1;
  x = Math.round(x * 1e6) / 1e6;
  if (x >= 1) x = 0;                 // rounding up to the seam wraps to 0
  const y = Math.min(1, Math.max(0, (90 - pitch) / 180));
  return [x, Math.round(y * 1e6) / 1e6];
}

/** Pano fractions (x may be unwrapped) -> Pannellum {pitch, yaw}, yaw in [-180, 180). */
function ogFromXY(x, y) {
  return {pitch: 90 - y * 180, yaw: ogWrap(x) * 360 - 180};
}

function ogWrap(x) {
  const r = x - Math.floor(x);
  return r >= 1 ? 0 : r;
}
function ogStep(prev, x) {
  return x + Math.round(prev - x);
}
function ogRound(v, dp) {
  const k = 10 ** dp;
  return Math.round(v * k) / k;
}

/** The ring with x made continuous (each step the short way round), first vertex in [0, 1). */
function ogUnwrap(vertices) {
  const out = [];
  for (const [x, y] of vertices) {
    const w = ogWrap(x);
    out.push([ogRound(out.length ? ogStep(out[out.length - 1][0], w) : w, 9), y]);
  }
  return out;
}

function ogVec(p) {
  const lon = (p[0] - 0.5) * 2 * Math.PI, lat = (0.5 - p[1]) * Math.PI, c = Math.cos(lat);
  return [c * Math.sin(lon), Math.sin(lat), c * Math.cos(lon)];
}
function ogDot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function ogCross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function ogAngle(a, b) {
  const n = ogCross(a, b);
  return Math.atan2(Math.sqrt(ogDot(n, n)), ogDot(a, b));
}
function ogVecXY(v) {
  const n = Math.sqrt(ogDot(v, v));
  return [ogWrap(Math.atan2(v[0], v[2]) / (2 * Math.PI) + 0.5),
          0.5 - Math.asin(Math.max(-1, Math.min(1, v[1] / n))) / Math.PI];
}

/** The closed ring as unwrapped points at most maxStepDeg apart along its great-circle edges. */
function ogDensify(vertices, maxStepDeg = 0.5) {
  const ring = ogUnwrap(vertices);
  const out = [ring[0]];
  ring.forEach((a, i) => {
    const b = ring[(i + 1) % ring.length];
    const va = ogVec(a), vb = ogVec(b), w = ogAngle(va, vb);
    const n = Math.max(1, Math.ceil(w / OG_RAD / maxStepDeg - 1e-9));
    for (let k = 1; k < n; k++) {
      const s = Math.sin(w * (n - k) / n), t = Math.sin(w * k / n);
      const p = ogVecXY([0, 1, 2].map((c) => s * va[c] + t * vb[c]));
      out.push([ogStep(out[out.length - 1][0], p[0]), p[1]]);
    }
    out.push([ogStep(out[out.length - 1][0], b[0]), b[1]]);
  });
  return out;
}

function ogPointArcDeg(p, a, b) {
  const n = ogCross(a, b), nn = Math.sqrt(ogDot(n, n));
  if (nn > 1e-12 && ogDot(ogCross(n, a), p) >= 0 && ogDot(ogCross(b, n), p) >= 0) {
    return Math.abs(Math.asin(Math.max(-1, Math.min(1, ogDot(n, p) / nn)))) / OG_RAD;
  }
  return Math.min(ogAngle(p, a), ogAngle(p, b)) / OG_RAD;
}

/** Whether the ring holds (x, y): the seam and a ring that winds round the nadir included, edges inside. */
function ogPointInPolygon(vertices, x, y) {
  const p = ogVec([x, y]), vs = vertices.map(ogVec);
  if (vs.some((v, i) => ogPointArcDeg(p, v, vs[(i + 1) % vs.length]) <= OG_EDGE_TOL_DEG)) return true;
  let path = ogDensify(vertices);
  const first = path[0], last = path[path.length - 1];
  if (Math.abs(last[0] - first[0]) >= 0.5) path = path.concat([[last[0], 1], [first[0], 1], first]);
  const wx = ogWrap(x);
  let lo = Infinity, hi = -Infinity, inside = false;      // the parity over all copies: a ring can span more than one turn
  for (const q of path) { lo = Math.min(lo, q[0]); hi = Math.max(hi, q[0]); }
  for (let px = wx + Math.floor(lo - wx); px <= hi + 1; px += 1) {
    for (let i = 1; i < path.length; i++) {
      const [x1, y1] = path[i - 1], [x2, y2] = path[i];
      if ((y1 > y) !== (y2 > y) && px < x1 + (y - y1) * (x2 - x1) / (y2 - y1)) inside = !inside;
    }
  }
  return inside;
}

/** Whether two edges that share no vertex cross. */
function ogSelfIntersects(vertices) {
  const vs = vertices.map(ogVec), n = vs.length;
  for (let i = 0; i < n; i++) {
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      const a = vs[i], b = vs[(i + 1) % n], c = vs[j], d = vs[(j + 1) % n];
      const m = ogCross(a, b), k = ogCross(c, d);
      if (ogDot(m, c) * ogDot(m, d) < 0 && ogDot(k, a) * ogDot(k, b) < 0) {
        const p = ogCross(m, k);
        if ((ogDot(p, a) + ogDot(p, b)) * (ogDot(p, c) + ogDot(p, d)) > 0) return true;
      }
    }
  }
  return false;
}

/** {c, r, up}: the plane tangent at the vertices' centroid. */
function ogTangent(vertices) {
  let c = [0, 0, 0];
  for (const v of vertices.map(ogVec)) c = c.map((s, i) => s + v[i]);
  const n = Math.sqrt(ogDot(c, c)) || 1;
  c = c.map((s) => s / n);
  let r = ogCross([0, 1, 0], c);
  const rn = Math.sqrt(ogDot(r, r));
  r = rn > 1e-9 ? r.map((s) => s / rn) : [1, 0, 0];
  return {c, r, up: ogCross(c, r)};
}

/** The same vertices in angular order about their centroid, starting from the first. */
function ogReorderConvex(vertices) {
  const f = ogTangent(vertices), tau = 2 * Math.PI;
  const angle = (v) => Math.atan2(ogDot(ogVec(v), f.up), ogDot(ogVec(v), f.r));
  const a0 = angle(vertices[0]);
  const turn = (v) => (((a0 - angle(v)) % tau) + tau) % tau;
  return ogUnwrap([vertices[0]].concat(vertices.slice(1).sort((a, b) => turn(a) - turn(b))));
}

/**
 * Screen position [x, y] in CSS px of a point in a view {pitch, yaw, hfov, width, height}, or null when it is
 * behind the camera.
 */
function ogProject(pitch, yaw, view) {
  const ps = Math.sin(pitch * OG_RAD), pc = Math.cos(pitch * OG_RAD);
  const vs = Math.sin(view.pitch * OG_RAD), vc = Math.cos(view.pitch * OG_RAD);
  const yc = Math.cos((view.yaw - yaw) * OG_RAD), ys = Math.sin((view.yaw - yaw) * OG_RAD);
  const z = ps * vs + pc * yc * vc;
  if (z <= 1e-6) return null;
  const f = view.width / Math.tan(view.hfov * OG_RAD / 2) / 2;
  return [view.width / 2 - f * ys * pc / z, view.height / 2 - f * (ps * vc - pc * yc * vs) / z];
}

/** The view that shows a ring at three times its size: {pitch, yaw, hfov}. aspect = width / height. */
function ogFitView(vertices, aspect) {
  const f = ogTangent(vertices);
  let half = 0;
  for (const v of vertices.map(ogVec)) {
    const z = Math.max(ogDot(v, f.c), 0.05);
    half = Math.max(half, Math.abs(ogDot(v, f.r)) / z, Math.abs(ogDot(v, f.up)) / z * aspect);
  }
  const at = ogVecXY(f.c), look = ogFromXY(at[0], at[1]);
  return {pitch: look.pitch, yaw: look.yaw, hfov: ogClampHfov(2 * Math.atan(3 * half) / OG_RAD)};
}
/** The view for a mark with no shape: 10 m of flat ground at that point fills about half its width. */
function ogFitPoint(x, y) {
  const look = ogFromXY(x, y);
  const t = Math.tan(Math.max(2, -look.pitch) * OG_RAD) / OG_CAMERA_HEIGHT_M;     // 1 / ground distance
  return {pitch: look.pitch, yaw: look.yaw, hfov: Math.max(30, ogClampHfov(2 * Math.atan(2 * 5 * t) / OG_RAD))};
}
/** Whether an item is on screen: its centre is, or the middle of the view lies in its shape. */
function ogInView(item, view) {
  const c = ogFromXY(item.x, item.y), at = ogProject(c.pitch, c.yaw, view);
  if (at && at[0] >= 0 && at[0] <= view.width && at[1] >= 0 && at[1] <= view.height) return true;
  const mid = ogToXY(view.pitch, view.yaw);
  return !!item.vertices && ogPointInPolygon(item.vertices, mid[0], mid[1]);
}
function ogClampHfov(h) {
  return Math.min(OG_OPENING.hfov, Math.max(OG_MIN_HFOV, h));
}

// ---------------------------------------------------------------------------------------------- state
function ogClone(v) { return JSON.parse(JSON.stringify(v)); }
function ogInitState() { return {panos: {}, review_notes: {summary: ''}}; }
function ogInitPano() {
  return {opened_at: null, visits: 0, active_ms: 0, done: false, note: '', seeds: {}, proposals: {}, polygons: [],
          draft: null};
}
function ogUndecided() {
  return {status: 'undecided', polygon_id: null, t_shown_ms: null, t_decided_ms: null, rubric_sha256: null,
          proposals_sha256: null};
}
function ogPano(state, id) { return state.panos[id] || ogInitPano(); }

/**
 * What a panorama asks the rater to decide, left to right: every suggested shape, and every earlier mark that has
 * no shape. A shape he already decided on keeps the vertices he saw (a rebuilt page may carry others: suggestion ids
 * name their content), and a new shape for a mark that is already settled is not asked again.
 * [{key, kind: 'proposal'|'seed', status, polygon_id, seed, source?, vertices?, x, y, label}]
 */
function ogItems(cp, p) {
  const items = [], shaped = new Set(), seen = new Set();
  const settled = (sid) => sid && p.seeds[sid] && p.seeds[sid].status !== 'undecided';
  const add = (id, shape) => {
    const rec = p.proposals[id] || ogUndecided();
    if (rec.status === 'undecided' && settled(shape.seed)) return;
    seen.add(id);
    if (shape.seed) shaped.add(shape.seed);
    const at = ogVecXY(ogTangent(shape.vertices).c);
    items.push({key: id, kind: 'proposal', status: rec.status, polygon_id: rec.polygon_id, seed: shape.seed || null,
                source: shape.source, vertices: shape.vertices, x: at[0], y: at[1]});
  };
  for (const v of cp.proposals) add(v.id, (p.proposals[v.id] && p.proposals[v.id].shape) || v);
  for (const id of Object.keys(p.proposals)) {
    if (!seen.has(id) && p.proposals[id].shape && p.proposals[id].status !== 'undecided') add(id, p.proposals[id].shape);
  }
  for (const s of cp.seeds) {
    if (shaped.has(s.id)) continue;
    const rec = p.seeds[s.id] || ogUndecided();
    items.push({key: s.id, kind: 'seed', status: rec.status, polygon_id: rec.polygon_id, seed: s.id, x: s.x, y: s.y});
  }
  items.sort((a, b) => a.x - b.x || (a.key < b.key ? -1 : 1));
  items.forEach((it, i) => { it.label = (it.kind === 'proposal' ? 'S' : 'M') + (i + 1); });
  return items;
}
function ogUndecidedItems(cp, p) { return ogItems(cp, p).filter((it) => it.status === 'undecided'); }

/** Sum of the gaps between successive times (ms), each capped, so a coffee break counts as one cap. */
function ogActiveMs(times, capMs) {
  let sum = 0;
  for (let i = 1; i < times.length; i++) sum += Math.min(Math.max(0, times[i] - times[i - 1]), capMs);
  return sum;
}

/**
 * One action on one panorama: {state, ok, msg, polygon?}. `state` is new; when ok is false it is the one given.
 * a = {type, id, now (epoch ms), ...}; cfg is the page config (panos, build, rubricSha, idleCapMs).
 *   open                         a visit; the first sets the zero of every time
 *   tick {ms}                    active time
 *   shown {key}                  the page flew to that item
 *   vertex {x, y, key?, flags?}  adds a vertex (starts an outline, for item `key` if given)
 *   replace {key, flags?}        starts an outline that will replace that item
 *   unvertex | cancel | close    last vertex off | outline dropped | outline finished
 *   draftflag {flag}
 *   accept | reject | toofar {key}, same {key, polygon}, reopen {key}
 *   edit {polygon, index, x, y, ms}, delete {polygon}, flag {polygon, flag}
 *   done {done}, note {text}, summary {text}
 */
function ogApply(state, a, cfg) {
  const s = ogClone(state);
  if (a.type === 'summary') {
    s.review_notes = {summary: String(a.text || '')};
    return {state: s, ok: true, msg: ''};
  }
  const cp = cfg.panos.find((q) => q.id === a.id);
  const p = s.panos[a.id] = ogPano(s, a.id);
  const no = (msg) => ({state, ok: false, msg});
  const yes = (msg, polygon) => {
    // A finished panorama that gained something undecided is no longer finished.
    if (p.done && a.type !== 'done' && (p.draft || ogUndecidedItems(cp, p).length)) {
      p.done = false;
      msg = (msg + ' This panorama is no longer marked done.').trim();
    }
    return {state: s, ok: true, msg, polygon: polygon || null};
  };
  const t = p.opened_at == null ? 0 : Math.max(0, a.now - Date.parse(p.opened_at));
  const hashes = {rubric_sha256: cfg.rubricSha, proposals_sha256: cfg.build.proposals_sha256};
  const item = a.key == null ? null : ogItems(cp, p).find((it) => it.key === a.key);
  const poly = a.polygon == null ? null : p.polygons.find((q) => q.id === a.polygon);
  const flags = (list) => OG_FLAGS.filter((f) => (list || []).includes(f));
  const toggle = (list, f) => flags(list.includes(f) ? list.filter((g) => g !== f) : list.concat([f]));
  const recOf = (kind, id) => {
    const rec = p[kind][id] = p[kind][id] || ogUndecided();
    return rec;
  };
  /** Settle an item: its suggestion gets `status`, the mark under it `seedStatus`. */
  const settle = (it, status, seedStatus, polygonId) => {
    if (it.kind === 'proposal') {
      Object.assign(recOf('proposals', it.key), {status, polygon_id: polygonId, t_decided_ms: t,
        shape: {source: it.source, seed: it.seed, vertices: it.vertices}}, hashes);
    }
    if (it.seed) {
      Object.assign(recOf('seeds', it.seed), {status: seedStatus, polygon_id: polygonId, t_decided_ms: t}, hashes);
    }
  };
  const unsettle = (rec) => {
    const shown = rec.t_shown_ms;
    for (const k of Object.keys(rec)) delete rec[k];
    Object.assign(rec, ogUndecided(), {t_shown_ms: shown});
  };
  const shownAt = (it) => {
    if (!it) return null;
    const rec = it.kind === 'proposal' ? p.proposals[it.key] : p.seeds[it.key];
    return rec ? rec.t_shown_ms : null;
  };
  const sinceShown = (it) => (shownAt(it) == null ? 0 : ogActiveMs([shownAt(it), t], cfg.idleCapMs));
  const addPolygon = (q) => {
    const n = 1 + Math.max(0, ...p.polygons.map((o) => Number(o.id.slice(1))));
    const made = Object.assign({id: 'p' + n}, q, hashes);
    p.polygons.push(made);
    return made.id;
  };
  const startDraft = (it, replace) => {
    p.draft = {key: it ? it.key : null, replace, vertices: [], flags: flags(a.flags), t_first_ms: t, t_last_ms: t,
               active_ms: sinceShown(it)};
  };
  const busy = OG_BUSY;

  switch (a.type) {
    case 'open':
      if (p.opened_at == null) p.opened_at = new Date(a.now).toISOString();
      p.visits += 1;
      return yes('');
    case 'tick':
      p.active_ms += Math.max(0, Math.round(a.ms));
      return yes('');
    case 'note':
      p.note = String(a.text || '');
      return yes('');
    case 'shown':
      if (!item || item.status !== 'undecided') return no('');
      if (item.kind === 'proposal') recOf('proposals', item.key).t_shown_ms = t;
      if (item.seed) recOf('seeds', item.seed).t_shown_ms = t;
      return yes('');
    case 'replace':
      if (p.draft) return no(busy);
      if (!item || item.status !== 'undecided') return no('Nothing undecided to redraw here.');
      startDraft(item, true);
      return yes(`Redrawing ${item.label}: click its corners, then click the first corner or press c.`);
    case 'vertex': {
      if (!p.draft) startDraft(item && item.status === 'undecided' ? item : null, false);
      const d = p.draft;
      if (d.vertices.length) d.active_ms += ogActiveMs([d.t_last_ms, t], cfg.idleCapMs);
      else {
        d.active_ms = sinceShown(d.key && ogItems(cp, p).find((it) => it.key === d.key));
        d.t_first_ms = t;
      }
      d.t_last_ms = t;
      d.vertices = ogUnwrap(d.vertices.concat([[a.x, a.y]]));
      return yes(`Corner ${d.vertices.length}.`);
    }
    case 'unvertex':
      if (!p.draft) return no('No outline in progress.');
      if (p.draft.vertices.length > 1) p.draft.vertices.pop();
      else p.draft = null;
      return yes(p.draft ? `Corner removed; ${p.draft.vertices.length} left.` : 'Outline dropped.');
    case 'cancel':
      if (!p.draft) return no('');
      p.draft = null;
      return yes('Outline dropped; u brings it back.');
    case 'draftflag':
      if (!p.draft) return no('');
      p.draft.flags = toggle(p.draft.flags, a.flag);
      return yes(`${a.flag}: ${p.draft.flags.includes(a.flag) ? 'on' : 'off'}.`);
    case 'close': {
      const d = p.draft;
      if (!d) return no('No outline in progress.');
      if (d.vertices.length < 3) return no('An outline needs at least three corners.');
      const crossed = ogSelfIntersects(d.vertices);
      const ring = crossed ? ogReorderConvex(d.vertices) : d.vertices;
      let it = d.key ? ogItems(cp, p).find((q) => q.key === d.key && q.status === 'undecided') : null;
      // Without r, an outline settles only a bare mark that it holds.
      if (it && !d.replace && !(it.kind === 'seed' && ogPointInPolygon(ring, it.x, it.y))) it = null;
      const id = addPolygon({vertices: ring, origin: 'drawn', proposal_id: null,
        replaces: it && it.kind === 'proposal' ? [it.key] : [], seed: it ? it.seed : null, flags: flags(d.flags),
        reordered: crossed, t_first_ms: d.t_first_ms, t_last_ms: t,
        active_ms: d.active_ms + ogActiveMs([d.t_last_ms, t], cfg.idleCapMs), n_edits: 0});
      p.draft = null;
      if (it) settle(it, 'replaced', 'outlined', id);
      return yes(`Outline ${id.slice(1)} added${it ? ` for ${it.label}` : ''}.` +
        (crossed ? ' Its edges crossed, so its corners were put in order: check the shape.' : ''), id);
    }
    case 'accept': {
      if (p.draft) return no(busy);
      if (!item || item.status !== 'undecided') return no('Nothing undecided to accept.');
      if (item.kind === 'seed') return no('This mark has no suggested shape: click the corners of its crosswalk.');
      const id = addPolygon({vertices: ogClone(item.vertices), origin: 'proposal', proposal_id: item.key, replaces: [],
        seed: item.seed, flags: flags(a.flags), reordered: false, t_first_ms: t, t_last_ms: t,
        active_ms: sinceShown(item), n_edits: 0});
      settle(item, 'accepted', 'outlined', id);
      return yes(`${item.label} accepted as outline ${id.slice(1)}.`, id);
    }
    case 'same': {
      if (p.draft) return no(busy);
      if (!item || item.status !== 'undecided') return no('Nothing undecided here.');
      if (!poly) return no('Select the outline that already covers it first.');
      if (item.kind === 'proposal') poly.replaces.push(item.key);
      if (item.seed && !poly.seed) poly.seed = item.seed;
      settle(item, 'replaced', 'outlined', poly.id);
      return yes(`${item.label} is the same crosswalk as outline ${poly.id.slice(1)}.`, poly.id);
    }
    case 'reject':
      if (p.draft) return no(busy);
      if (!item || item.status !== 'undecided') return no('Nothing undecided to reject.');
      settle(item, 'rejected', 'withdrawn', null);
      return yes(`${item.label}: no crosswalk there.`);
    case 'toofar':
      if (p.draft) return no(busy);
      if (cfg.scope !== 'within_gate') return no('On this page far crosswalks are outlined too.');
      if (!item || item.status !== 'undecided') return no('Nothing undecided here.');
      settle(item, 'too_far', 'too_far', null);
      return yes(`${item.label}: too far.`);
    case 'reopen':
      if (!item || item.status === 'undecided') return no('');
      if (item.polygon_id) return no('Delete its outline to decide it again.');
      if (item.kind === 'proposal') unsettle(p.proposals[item.key]);
      if (item.seed) unsettle(p.seeds[item.seed]);
      return yes(`${item.label} is open again.`);
    case 'delete': {
      if (!poly) return no('Select an outline first.');
      p.polygons = p.polygons.filter((q) => q !== poly);
      for (const kind of ['seeds', 'proposals']) {
        for (const rec of Object.values(p[kind])) if (rec.polygon_id === poly.id) unsettle(rec);
      }
      return yes(`Outline ${poly.id.slice(1)} deleted; u brings it back.`);
    }
    case 'flag':
      if (!poly) return no('Select an outline first.');
      poly.flags = toggle(poly.flags, a.flag);
      return yes(`Outline ${poly.id.slice(1)}, ${a.flag}: ${poly.flags.includes(a.flag) ? 'on' : 'off'}.`, poly.id);
    case 'edit': {
      if (!poly || !poly.vertices[a.index]) return no('');
      const ring = poly.vertices.slice();
      ring[a.index] = [a.x, a.y];
      const crossed = ogSelfIntersects(ring);
      poly.vertices = crossed ? ogReorderConvex(ring) : ogUnwrap(ring);
      if (crossed) poly.reordered = true;
      if (poly.origin === 'proposal') poly.origin = 'edited';
      poly.n_edits += 1;
      poly.t_last_ms = t;
      poly.active_ms += Math.min(Math.max(0, Math.round(a.ms || 0)), cfg.idleCapMs);
      return yes(`Outline ${poly.id.slice(1)} changed.` + (crossed ? ' Its edges crossed, so its corners were put in order.' : ''),
                 poly.id);
    }
    case 'done': {
      if (!a.done) {
        p.done = false;
        return yes('Not done.');
      }
      if (p.draft) return no(busy);
      const left = ogUndecidedItems(cp, p).length;
      if (left) return no(`Not done yet: ${left} still to decide (n goes to the next one).`);
      p.done = true;
      return yes(`Panorama done with ${p.polygons.length} outline${p.polygons.length === 1 ? '' : 's'}.`);
    }
    default:
      return no('');
  }
}

/** What one undo step keeps of a panorama: its decisions, not its note or its clock. */
function ogSnapshot(state, id) {
  const p = ogPano(state, id);
  return ogClone({id, done: p.done, seeds: p.seeds, proposals: p.proposals, polygons: p.polygons, draft: p.draft});
}
function ogRestore(state, snap) {
  const s = ogClone(state), {id, ...part} = ogClone(snap);
  s.panos[id] = Object.assign(ogPano(s, id), part);
  return s;
}

// ----------------------------------------------------------------------------------------------- keys
/** Whether deciding input is off. flight = {active, endedAt}: a fly-to, or the panorama loading. */
function ogLocked(flight, now) {
  return flight.active || now - flight.endedAt < OG_INPUT_LOCK_MS;
}

const OG_KEYS = {enter: 'accept', x: 'reject', r: 'replace', t: 'toofar', s: 'same', n: 'next', c: 'close', m: 'centre',
                 z: 'unvertex', u: 'undo', escape: 'cancel', delete: 'delete', backspace: 'delete', ']': 'pano+',
                 '[': 'pano-', 1: 'flag0', 2: 'flag1', 3: 'flag2'};
const OG_VIEW_KEYS = {arrowleft: 'left', arrowright: 'right', arrowup: 'up', arrowdown: 'down', '+': 'in', '=': 'in',
                      '-': 'out', _: 'out'};
const OG_DECIDING = new Set(['accept', 'reject', 'replace', 'toofar', 'same', 'next', 'done', 'flag0', 'flag1', 'flag2']);

/**
 * The action a keydown asks for, or null. ctx = {tag (of the focused element), drawing, locked, arriving}.
 * Only look and zoom keys repeat. With a control focused every key is the control's own. A new press of a shortcut
 * that cannot be taken gives 'wait' or 'focused', so that the page says so. Done has no suggestion under it, so it
 * waits only while a panorama opens (arriving).
 */
function ogKeyAction(ev, ctx) {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(ctx.tag)) return null;
  if (['BUTTON', 'A', 'SUMMARY'].includes(ctx.tag)) {
    const its = ['Enter', 'Escape'].includes(ev.key) || OG_VIEW_KEYS[String(ev.key).toLowerCase()];     // arrows scroll the page
    return !its && !ev.repeat && ogKeyAction(ev, {tag: ''}) ? 'focused' : null;
  }
  const k = String(ev.key).toLowerCase();
  if (ev.altKey) return null;
  if (ev.ctrlKey || ev.metaKey) return k === 'z' && !ev.shiftKey && !ev.repeat ? 'undo' : null;
  if (OG_VIEW_KEYS[k]) return OG_VIEW_KEYS[k];
  if (ev.repeat) return null;
  const act = k === 'd' && ev.shiftKey ? 'done' : OG_KEYS[k] || null;
  if (OG_DECIDING.has(act)) {
    if (act === 'done' ? ctx.arriving : ctx.locked) return 'wait';
    if (ctx.drawing && !act.startsWith('flag')) return 'drawing';     // say how to finish; decide nothing
  }
  return act;
}

/**
 * What a press and release on the panorama does: {act, msg}, act one of 'vertex', 'close', 'outline', 'item', null.
 * c = {ready, moved (px), ms, pan (Space held), flying, twice (same spot again), shift, corners (of the outline in
 * progress), hit (kind of thing under the press)}. Shift+click is always a corner. A click that does nothing gives msg.
 */
function ogClick(c) {
  const none = (msg) => ({act: null, msg});
  if (!c.ready) return none(OG_LOADING);
  if (c.moved > 5) return none('');                      // he looked round
  if (c.pan) return none('Space is for looking round: let go of it to put a corner.');
  if (c.flying) return none('Click not counted: the view was still moving. Click again.');
  if (c.ms >= 800) return none('Held too long for a click, so no corner. Click again.');
  if (c.twice) {                                         // the second press of a double-click never adds a corner
    if (c.corners >= 3) return {act: 'close', msg: ''};
    return none(c.hit && !c.corners ? '' : 'Clicked twice on one spot: counted once.');
  }
  if (c.shift || !c.hit) return {act: 'vertex', msg: ''};
  if (c.hit === 'first') return {act: 'close', msg: ''};
  if (c.hit === 'corner') return none('Drag that corner to move it. For a new corner here, Shift+click.');
  return {act: c.hit, msg: ''};
}

/** Whether a Space keydown means "pan" and not the focused control's own use of it. */
function ogSpacePans(ctx) {
  return !!ctx.overViewer && !['TEXTAREA', 'INPUT', 'BUTTON', 'A', 'SUMMARY', 'SELECT'].includes(ctx.tag);
}

// ---------------------------------------------------------------------------------- storage and export
function ogKey(cfg) { return `outlinegt:${cfg.sheet}:${cfg.itemsSha}`; }

function ogStateOf(v) {
  if (!v || typeof v !== 'object' || !v.panos || typeof v.panos !== 'object') throw new Error('not a saved state');
  const s = ogInitState();
  for (const [id, p] of Object.entries(v.panos)) s.panos[id] = Object.assign(ogInitPano(), p);
  s.review_notes = {summary: (v.review_notes && v.review_notes.summary) || ''};
  return s;
}

/** Whether work in the state was done under another rubric or other suggestions: '' or a sentence. */
function ogDrift(state, cfg) {
  const old = new Set();
  for (const p of Object.values(state.panos)) {
    for (const r of [...p.polygons, ...Object.values(p.seeds), ...Object.values(p.proposals)]) {
      if (r.rubric_sha256 && r.rubric_sha256 !== cfg.rubricSha) old.add('instructions');
      if (r.proposals_sha256 && r.proposals_sha256 !== cfg.build.proposals_sha256) old.add('suggested shapes');
    }
  }
  return old.size ? `The ${[...old].join(' and ')} changed since some of this was done. All of your work is kept.` : '';
}

/**
 * Read the saved state: {state, msg, error, writable}. An unreadable value is copied to a backup key first; if
 * even that fails nothing may be written over it (writable: false).
 */
function ogLoad(storage, cfg, now) {
  const key = ogKey(cfg);
  let raw = null;
  try {
    raw = storage.getItem(key);
  } catch (e) {
    return {state: ogInitState(), msg: 'This browser will not save work on this page: export before you close it.',
            error: true, writable: false};
  }
  if (raw == null) return {state: ogInitState(), msg: '', error: false, writable: true};
  try {
    const state = ogStateOf(JSON.parse(raw));
    return {state, msg: ogDrift(state, cfg), error: false, writable: true};
  } catch (e) {
    try {
      storage.setItem(`${key}:corrupt-${now}`, raw);
    } catch (e2) {
      return {state: ogInitState(), msg: 'Saved work could not be read or backed up. Nothing will be saved here: export ' +
              'before you close the page.', error: true, writable: false};
    }
    return {state: ogInitState(), msg: 'Saved work could not be read; it is kept under a backup key.', error: true,
            writable: true};
  }
}

/** Save; '' or the sentence to show. */
function ogSave(storage, cfg, state, now) {
  try {
    storage.setItem(ogKey(cfg), JSON.stringify(Object.assign({}, state, {saved_at: new Date(now).toISOString()})));
    return '';
  } catch (e) {
    return 'Saving failed (storage full or blocked): export now and keep the file.';
  }
}

/**
 * What another tab saved since this one last read or wrote `seen` (the raw string): {state, raw}, or null. Asked
 * before every change, because a storage event may never come (WebKit drops it for a reloaded page opened from disk).
 */
function ogNewer(storage, cfg, seen, now) {
  let raw = null;
  try { raw = storage.getItem(ogKey(cfg)); } catch (e) { return null; }
  if (raw == null || raw === seen) return null;
  try {
    return {state: ogStateOf(JSON.parse(raw)), raw};
  } catch (e) {
    try { storage.setItem(`${ogKey(cfg)}:corrupt-${now}`, raw); } catch (e2) { /* no room for a copy */ }
    return null;
  }
}

/** The outline_gt/1 export (docs/outline-gt.md). */
function ogExport(state, cfg, now) {
  const panos = {};
  let nDone = 0;
  for (const cp of cfg.panos) {
    const p = ogPano(state, cp.id);
    if (p.done) nDone += 1;
    const dec = (rec) => ({status: rec.status, polygon_id: rec.polygon_id, t_shown_ms: rec.t_shown_ms,
      t_decided_ms: rec.t_decided_ms, rubric_sha256: rec.rubric_sha256, proposals_sha256: rec.proposals_sha256});
    const e = {
      source: cp.source, image_sha256: cp.image_sha256, width: cp.width, height: cp.height, mode: cp.mode,
      done: p.done, note: p.note, exhaustive_for: p.done ? {[cfg.labelType]: cfg.questionId} : {},
      opened_at: p.opened_at, active_ms: p.active_ms, visits: p.visits,
      seeds: cp.seeds.map((q) => Object.assign({id: q.id, kind: q.kind, x: q.x, y: q.y, unsure: !!q.unsure},
                                               dec(p.seeds[q.id] || ogUndecided()))),
      proposals: ogItems(cp, p).filter((it) => it.kind === 'proposal').map((it) => Object.assign(
        {id: it.key, source: it.source, seed: it.seed, vertices: it.vertices}, dec(p.proposals[it.key] || ogUndecided()))),
      polygons: p.polygons.map((q) => ({id: q.id, vertices: q.vertices, origin: q.origin, proposal_id: q.proposal_id,
        replaces: q.replaces, seed: q.seed, flags: q.flags, reordered: q.reordered, t_first_ms: q.t_first_ms,
        t_last_ms: q.t_last_ms, active_ms: q.active_ms, n_edits: q.n_edits, rubric_sha256: q.rubric_sha256,
        proposals_sha256: q.proposals_sha256})),
    };
    if (p.draft) e.draft = p.draft;     // an unfinished outline: not GT, kept so that an export loses nothing
    panos[cp.id] = e;
  }
  return ogClone({
    schema: 'outline_gt/1', sheet: cfg.sheet, items_sha256_16: cfg.itemsSha, label_type: cfg.labelType,
    question_id: cfg.questionId, rubric_text: cfg.rubricText, rubric_sha256: cfg.rubricSha, judgment_kind: 'outline',
    unit: 'polygon', key: 'pano+polygon', frame: 'equirect_norm', edge: 'great_circle',
    seam: 'vertex x is unwrapped: continuous along the ring, first vertex in [0, 1); wrap with x mod 1',
    range_gate_deg: cfg.rangeGateDeg, exhaustive_scope: cfg.scope, rater: cfg.rater,
    exported_at: new Date(now).toISOString(), n_panos: cfg.panos.length, n_done: nDone,
    complete: nDone === cfg.panos.length, shown_to_rater: cfg.shownToRater, build: cfg.build,
    proposal_sources: cfg.proposalSources, idle_cap_ms: cfg.idleCapMs, panos,
    review_notes: {summary: state.review_notes.summary || ''},
  });
}

/** An export back into a state: {state, warnings}. Throws when the file is for another page. */
function ogImport(o, cfg) {
  if (!o || o.schema !== 'outline_gt/1') throw new Error('that file is not an outline export');
  if (o.sheet !== cfg.sheet || o.label_type !== cfg.labelType || o.items_sha256_16 !== cfg.itemsSha) {
    throw new Error('that file is for another page');
  }
  const state = ogInitState(), warnings = [];
  state.review_notes.summary = (o.review_notes && o.review_notes.summary) || '';
  for (const cp of cfg.panos) {
    const e = o.panos && o.panos[cp.id];
    if (!e) continue;
    const p = ogInitPano();
    for (const k of ['opened_at', 'visits', 'active_ms', 'done', 'note', 'polygons']) p[k] = e[k];
    p.draft = e.draft || null;
    for (const kind of ['seeds', 'proposals']) {
      for (const q of e[kind]) {
        const rec = ogUndecided();
        for (const k of Object.keys(rec)) if (q[k] !== undefined) rec[k] = q[k];
        if (kind === 'proposals' && q.status !== 'undecided') rec.shape = {source: q.source, seed: q.seed, vertices: q.vertices};
        p[kind][q.id] = rec;
      }
    }
    state.panos[cp.id] = p;
  }
  if (o.rubric_sha256 !== cfg.rubricSha) warnings.push('it was made under other instructions');
  if (!o.build || o.build.proposals_sha256 !== cfg.build.proposals_sha256) warnings.push('it was made with other suggested shapes');
  if (o.exhaustive_scope !== cfg.scope) warnings.push('it has another rule for far crosswalks');
  return {state: ogClone(state), warnings};
}

function ogExportName(cfg, now) {
  const stamp = new Date(now).toISOString().replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z');
  return `${cfg.sheet}__${cfg.rater}__${stamp}.json`;
}

// ------------------------------------------------------------------------------------------------ DOM
function ogMount(cfg) {
  const $ = (id) => document.getElementById(id);
  const order = cfg.panos.map((p) => p.id);
  const byId = new Map(cfg.panos.map((p) => [p.id, p]));
  const still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let storage = null;
  try { storage = window.localStorage; } catch (e) { storage = null; }
  let state = ogInitState();
  let writable = false, saveFailed = false;
  let seen = null;                   // the stored string this tab last read or wrote
  let undo = [];                     // ogSnapshot entries, newest last
  let current = null;                // pano id
  let itemKey = null;                // the item the page flew to
  let selected = null;               // polygon id
  let itemFlags = [];                // flags set on the current item before it has an outline
  let viewer = null, ready = false, arriving = true;      // arriving: this panorama has not come to rest yet
  let waiting = false;               // a press was refused because the view was moving: say when it will count
  let turnedFrom = null;             // the item that was current before a click on another suggestion's line
  let flight = {active: true, endedAt: 0};
  let lastInput = null, unsavedMs = 0;
  const stage = $('og-stage'), vEl = $('og-viewer'), over = $('og-overlay'), stripC = $('og-strip-canvas');
  // Pannellum focuses its container on every press. On a scrolled page that would scroll it between the press and the
  // release, and the corner would land far from the click.
  const focusViewer = vEl.focus.bind(vEl);
  vEl.focus = () => focusViewer({preventScroll: true});

  const cpano = () => byId.get(current);
  const pano = () => ogPano(state, current);
  const items = () => ogItems(cpano(), pano());
  const item = () => items().find((it) => it.key === itemKey) || null;
  const openItem = () => { const it = item(); return it && it.status === 'undecided' ? it : null; };
  const polygon = (id) => pano().polygons.find((q) => q.id === id) || null;

  function banner(msg, isError) {
    $('og-banner').textContent = msg;
    $('og-banner').hidden = !msg;
    $('og-banner').classList.toggle('og-error', !!isError);
  }
  function announce(msg) {
    if (!msg) return;
    waiting = false;
    $('og-status').textContent = msg;
    $('og-live').textContent = '';
    setTimeout(() => { $('og-live').textContent = msg; }, 30);
  }

  // ---- saving and time
  function save() {
    if (!writable) { saveFailed = true; return; }
    const bad = ogSave(storage, cfg, state, Date.now());
    if (!bad) seen = storage.getItem(ogKey(cfg));
    if (bad || saveFailed) banner(bad, true);      // a save that works again clears the failure
    saveFailed = !!bad;
  }
  /** Take over what another tab saved. True when it did: the change about to be made was meant for the old state. */
  function catchUp() {
    const got = writable ? ogNewer(storage, cfg, seen, Date.now()) : null;
    if (!got) return false;
    state = got.state;
    seen = got.raw;
    undo = [];
    unsavedMs = 0;
    if (selected && !polygon(selected)) selected = null;
    banner('This page changed in another tab, and this tab now shows that work. Use one tab only.', false);
    $('og-status').textContent = '';
    if (current) paint();
    return true;
  }
  /** Active time: gaps between inputs, each capped. Kept in memory and written with the next save. */
  function touch() {
    const now = Date.now();
    if (lastInput != null) unsavedMs += ogActiveMs([lastInput, now], cfg.idleCapMs);
    lastInput = now;
  }
  function flushTime() {
    if (!current || !unsavedMs) return;
    state = ogApply(state, {type: 'tick', id: current, ms: unsavedMs}, cfg).state;
    unsavedMs = 0;
  }
  for (const type of ['pointerdown', 'keydown', 'wheel', 'input']) {
    document.addEventListener(type, touch, {capture: true, passive: true});
  }
  document.addEventListener('visibilitychange', () => {
    if (!catchUp() && document.visibilityState === 'hidden' && unsavedMs) { flushTime(); save(); }
  });
  window.addEventListener('focus', catchUp);
  window.addEventListener('pagehide', () => { if (!catchUp() && unsavedMs) { flushTime(); save(); } });
  window.addEventListener('pageshow', (ev) => { if (ev.persisted) window.location.reload(); });   // it missed other tabs' saves
  window.addEventListener('beforeunload', (ev) => { if (saveFailed) ev.preventDefault(); });

  /** Apply one action to the current panorama, save, repaint. track: it can be undone. Returns the result. */
  function act(a, track = true) {
    if (catchUp()) return {ok: false, msg: ''};
    const full = Object.assign({id: current, now: Date.now()}, a);
    flushTime();
    const snap = track ? ogSnapshot(state, current) : null;
    const r = ogApply(state, full, cfg);
    if (r.ok) {
      state = r.state;
      if (track) undo = undo.concat([snap]).slice(-OG_UNDO_MAX);
      save();
      paint();
    }
    announce(r.msg);
    return r;
  }

  // ---- the view
  const viewNow = () => ({pitch: viewer.getPitch(), yaw: viewer.getYaw(), hfov: viewer.getHfov(),
                          width: vEl.clientWidth, height: vEl.clientHeight});
  function fly(v) {
    if (!viewer) return;
    flight = {active: true, endedAt: 0, startedAt: performance.now(), still: 0};
    viewer.lookAt(v.pitch, v.yaw, v.hfov, still ? false : OG_FLIGHT_MS);
  }
  function endFlight() {
    if (flight.active) flight = {active: false, endedAt: performance.now()};
  }
  const locked = () => ogLocked(flight, performance.now());
  const aspect = () => vEl.clientWidth / Math.max(1, vEl.clientHeight);

  function flyTo(it) {
    fly(it.kind === 'proposal' ? ogFitView(it.vertices, aspect()) : ogFitPoint(it.x, it.y));
  }
  function goTo(it) {
    itemKey = it.key;
    turnedFrom = null;
    itemFlags = [];
    selected = it.polygon_id;
    if (it.status === 'undecided') act({type: 'shown', key: it.key}, false);
    flyTo(it);
    paint();
  }
  /** To the next undecided item after the current one (wrapping), or back to the opening view. */
  function goNext(keepView) {
    const all = items(), at = all.findIndex((it) => it.key === itemKey);
    const next = all.slice(at + 1).concat(all.slice(0, at + 1)).find((it) => it.status === 'undecided');
    if (next) { goTo(next); return true; }
    itemKey = turnedFrom = null;
    itemFlags = [];
    if (!keepView) { selected = null; fly(OG_OPENING); }
    paint();
    return false;
  }

  // ---- decisions (from keys and buttons alike)
  function wait() { announce(ready && !arriving ? OG_WAIT : OG_LOADING); waiting = true; }
  function decide(type) {
    if (!viewer || !ready || (type === 'done' ? arriving : locked())) { wait(); return; }
    const it = openItem();
    if (type === 'done') {
      act({type: 'done', done: !pano().done});
      return;
    }
    if (type === 'next') {
      if (pano().draft) { announce(OG_BUSY); return; }
      if (!goNext()) announce('Nothing left to decide here: scan for missed crosswalks, then Shift+D.');
      return;
    }
    if (it && !pano().draft && !ogInView(it, viewNow())) {      // decide nothing he cannot see
      flyTo(it);
      announce(`${it.label} was out of view, so nothing was decided. Here it is: press again.`);
      return;
    }
    if (type === 'replace') {
      const r = act({type: 'replace', key: it && it.key, flags: itemFlags});
      if (r.ok) selected = null;
      paint();
      return;
    }
    const a = {type, key: it && it.key, flags: itemFlags};
    if (type === 'same') {
      const holds = it && pano().polygons.find((q) => ogPointInPolygon(q.vertices, it.x, it.y));
      a.polygon = selected || (holds && holds.id);
    }
    if (act(a).ok) goNext();
  }
  function setFlag(i) {
    if (!ready || locked()) { wait(); return; }
    const f = OG_FLAGS[i];
    if (pano().draft) act({type: 'draftflag', flag: f});
    else if (selected) act({type: 'flag', polygon: selected, flag: f});
    else if (openItem()) {
      itemFlags = itemFlags.includes(f) ? itemFlags.filter((g) => g !== f) : itemFlags.concat([f]);
      announce(`${f}: ${itemFlags.includes(f) ? 'on' : 'off'} for the outline this becomes.`);
      paint();
    } else announce('Select an outline first (click its edge, or its entry in the list).');
  }
  function addVertex(pitch, yaw) {
    const [x, y] = ogToXY(pitch, yaw), it = openItem();
    if (!pano().draft) selected = null;
    act({type: 'vertex', x, y, key: it && it.key, flags: itemFlags});
  }
  function closeDraft() {
    const forItem = pano().draft && pano().draft.key;
    const r = act({type: 'close'});
    if (!r.ok) return;
    selected = r.polygon;
    const now = items().find((it) => it.key === forItem);
    if (now && now.status === 'undecided') {          // drawn without r, and not over the mark: still his to say
      itemKey = now.key;
      announce(`${r.msg} ${now.label} is still undecided: s if it is this same crosswalk.`);
      paint();
    } else if (forItem) goNext();
    else paint();
  }
  function undoOne() {
    if (catchUp()) return;
    const snap = undo.pop();
    if (!snap) { announce('Nothing to undo.'); return; }
    const before = byId.get(snap.id);
    const wasOpen = new Set(ogUndecidedItems(before, ogPano(state, snap.id)).map((it) => it.key));
    flushTime();
    state = ogRestore(state, snap);
    save();
    selected = null;
    const back = ogUndecidedItems(before, ogPano(state, snap.id)).find((it) => !wasOpen.has(it.key));
    if (snap.id !== current) { show(snap.id); announce('Undone, on this panorama.'); return; }
    if (snap.draft) {
      itemKey = snap.draft.key;
      if (snap.draft.vertices.length && back) fly(ogFitView(snap.draft.vertices, aspect()));
    } else if (back) goTo(back);
    paint();
    announce('Undone.');
  }

  const actions = {
    accept: () => decide('accept'), reject: () => decide('reject'), replace: () => decide('replace'),
    toofar: () => decide('toofar'), same: () => decide('same'), next: () => decide('next'), done: () => decide('done'),
    flag0: () => setFlag(0), flag1: () => setFlag(1), flag2: () => setFlag(2),
    drawing: () => announce('An outline is in progress: c closes it, Esc drops it.'),
    wait, focused: () => announce('A button has the keyboard: Esc gives it back to the panorama.'),
    close: () => closeDraft(),
    centre: () => { if (ready && !flight.active) addVertex(viewer.getPitch(), viewer.getYaw()); else wait(); },
    unvertex: () => act({type: 'unvertex'}),
    cancel: () => { if (pano().draft) act({type: 'cancel'}); else { selected = null; paint(); } },
    delete: () => { if (pano().draft) announce(OG_BUSY); else if (act({type: 'delete', polygon: selected}).ok) { selected = null; paint(); } },
    undo: undoOne, 'pano+': () => step(1), 'pano-': () => step(-1),
    left: () => look(-1, 0), right: () => look(1, 0), up: () => look(0, 1), down: () => look(0, -1),
    in: () => zoom(1 / 1.15), out: () => zoom(1.15),
  };
  function look(dx, dy) {
    if (!ready) return;
    const v = viewNow(), k = v.hfov * 0.08;
    if (dx) viewer.setYaw(v.yaw + dx * k, false);
    if (dy) viewer.setPitch(v.pitch + dy * k, false);
  }
  function zoom(k) {
    if (ready) viewer.setHfov(viewer.getHfov() * k, false);
  }

  // ---- keyboard. A pointer click on a button hands the keys back to the panorama.
  document.addEventListener('keydown', (ev) => {
    const el = ev.target, tag = el && el.type === 'checkbox' ? 'BUTTON' : (el && el.tagName) || '';
    if (ev.key === ' ') {
      if (panMode) { ev.preventDefault(); return; }
      if (!ev.repeat && ogSpacePans({overViewer, tag})) { ev.preventDefault(); setPan(true); }
      return;
    }
    if (['BUTTON', 'TEXTAREA', 'SUMMARY'].includes(tag)) {
      if (tag === 'BUTTON' && ev.repeat && ev.key === 'Enter') ev.preventDefault();      // a held Enter presses it once
      if (ev.key === 'Escape') { ev.preventDefault(); vEl.focus(); return; }     // back to the shortcuts
    }
    const act1 = ogKeyAction(ev, {tag, drawing: !!(current && pano().draft), locked: !ready || locked(),
                                  arriving: !ready || arriving});
    if (act1) { ev.preventDefault(); actions[act1](); }
    else if (ev.key === 'Backspace' && !['INPUT', 'TEXTAREA'].includes(tag)) ev.preventDefault();
  });
  document.addEventListener('click', (ev) => {
    const b = ev.target.closest && ev.target.closest('button[data-act]');
    if (b) actions[b.dataset.act]();
    if ((ev.detail > 0 && ev.target.closest && ev.target.closest('button, input[type=checkbox], summary')) || (b && b.disabled)) {
      vEl.focus();
    }
  });
  $('og-done').addEventListener('change', () => { decide('done'); paint(); });

  // ---- pointer on the panorama
  let panMode = false, overViewer = false, mouse = null, down = null, lastClick = null, drag = null;
  function setPan(on) {
    panMode = on;
    stage.classList.toggle('og-panmode', on);
  }
  stage.addEventListener('pointerenter', () => { overViewer = true; });
  stage.addEventListener('pointerleave', () => { overViewer = false; mouse = null; dirty = true; });
  window.addEventListener('blur', () => setPan(false));
  document.addEventListener('keyup', (ev) => {
    if (ev.key !== ' ') return;
    if (panMode) ev.preventDefault();
    setPan(false);
  });
  const local = (ev) => {
    const b = vEl.getBoundingClientRect(), q = ev.touches && ev.touches[0] ? ev.touches[0] : ev;
    return {x: q.clientX - b.left, y: q.clientY - b.top, clientX: q.clientX, clientY: q.clientY};
  };
  const screen = (x, y, v) => { const c = ogFromXY(x, y); return ogProject(c.pitch, c.yaw, v); };
  const segDist = (p, a, b) => {
    const dx = b[0] - a[0], dy = b[1] - a[1], l = dx * dx + dy * dy;
    const t = l ? Math.max(0, Math.min(1, ((p.x - a[0]) * dx + (p.y - a[1]) * dy) / l)) : 0;
    return Math.hypot(p.x - a[0] - t * dx, p.y - a[1] - t * dy);
  };
  const nearRing = (p, ring, v) => {
    let best = Infinity;
    const pts = ogDensify(ring).map((q) => screen(q[0], q[1], v));
    for (let i = 1; i < pts.length; i++) if (pts[i - 1] && pts[i]) best = Math.min(best, segDist(p, pts[i - 1], pts[i]));
    return best;
  };
  const nearVertex = (p, ring, v) => {
    let best = -1, d = OG_HIT_PX;
    ring.forEach((q, i) => {
      const s = screen(q[0], q[1], v), e = s ? Math.hypot(p.x - s[0], p.y - s[1]) : Infinity;
      if (e <= d) { best = i; d = e; }
    });
    return best;
  };
  /** What a press lands on: the draft's first corner, a corner or edge of an outline, an open suggestion. */
  function hit(p) {
    if (!ready || panMode) return null;
    const v = viewNow(), d = pano().draft;
    if (d) return d.vertices.length >= 3 && nearVertex(p, d.vertices.slice(0, 1), v) === 0 ? {kind: 'first'} : null;
    const sel = selected && polygon(selected);
    if (sel) {
      const i = nearVertex(p, sel.vertices, v);
      if (i >= 0) return {kind: 'corner', id: sel.id, index: i};
    }
    for (const q of pano().polygons) if (nearRing(p, q.vertices, v) <= OG_HIT_PX) return {kind: 'outline', id: q.id};
    for (const it of items()) {
      if (it.kind === 'proposal' && it.status === 'undecided' && nearRing(p, it.vertices, v) <= OG_HIT_PX) return {kind: 'item', key: it.key};
    }
    return null;
  }
  const onChrome = (ev) => ev.target.closest && ev.target.closest('.pnlm-controls-container, .pnlm-control, .pnlm-about-msg');
  vEl.addEventListener('pointerdown', (ev) => {
    if (onChrome(ev)) { down = null; return; }
    const p = local(ev);
    down = {x: ev.clientX, y: ev.clientY, t: Date.now(), shift: ev.shiftKey, flying: flight.active,
            hit: ev.button === 0 && !ev.shiftKey ? hit(p) : null};       // Shift+click: a corner, whatever is there
    endFlight();                                     // Pannellum stops moving on a press
    if (down.hit && down.hit.kind === 'corner') {
      drag = {id: down.hit.id, index: down.hit.index, xy: null, t: Date.now()};
      try { vEl.setPointerCapture(ev.pointerId); } catch (e) { /* the drag still works inside the view */ }
    }
  }, true);
  // Pannellum pans from mousedown and touchstart, so a press on an outline has to stop there, not at pointerdown.
  for (const type of ['mousedown', 'touchstart']) {
    vEl.addEventListener(type, (ev) => {
      if (!down || !down.hit) return;
      ev.stopPropagation();
      ev.preventDefault();
      vEl.focus();
    }, {capture: true, passive: false});
  }
  vEl.addEventListener('pointermove', (ev) => {
    mouse = local(ev);
    dirty = true;
    if (drag) {
      if (drag.xy || Math.hypot(ev.clientX - down.x, ev.clientY - down.y) > 3) {
        const c = viewer.mouseEventToCoords(ev);
        drag.xy = ogToXY(c[0], c[1]);
      }
      return;
    }
    if (!down) stage.classList.toggle('og-hot', !ev.shiftKey && !!hit(mouse));
  }, true);
  vEl.addEventListener('pointercancel', () => { drag = null; down = null; dirty = true; }, true);
  vEl.addEventListener('pointerup', (ev) => {
    if (drag) {
      const g = drag;
      drag = null;
      down = null;
      if (g.xy) act({type: 'edit', polygon: g.id, index: g.index, x: g.xy[0], y: g.xy[1], ms: Date.now() - g.t});
      else announce(ogClick({ready, moved: 0, hit: 'corner'}).msg);
      dirty = true;
      return;
    }
    if (!down) return;
    const was = down, moved = Math.hypot(ev.clientX - was.x, ev.clientY - was.y);
    down = null;
    if (ev.button !== 0 || onChrome(ev)) return;
    const twice = lastClick && Date.now() - lastClick.t < 600 && Math.hypot(ev.clientX - lastClick.x, ev.clientY - lastClick.y) < 5;
    const d = pano().draft, h = was.hit;
    const does = ogClick({ready: !!viewer && ready, moved, ms: Date.now() - was.t, pan: panMode, flying: was.flying, twice,
                          shift: was.shift, corners: d ? d.vertices.length : 0, hit: h && h.kind});
    if (does.act) lastClick = {x: ev.clientX, y: ev.clientY, t: Date.now()};
    announce(does.msg);
    if (does.act === 'close') closeDraft();
    else if (does.act === 'outline') {
      selected = h.id;
      paint();
      announce(`Outline ${h.id.slice(1)} selected, no corner added. For a corner here, Shift+click.`);
    } else if (does.act === 'item') {
      if (h.key !== itemKey) turnedFrom = itemKey;
      itemKey = h.key;
      itemFlags = [];
      selected = null;
      act({type: 'shown', key: h.key}, false);
      if (item()) announce(`${item().label} is the current item, no corner added. For a corner here, Shift+click.`);
    } else if (does.act === 'vertex') {
      if (was.shift && !d && turnedFrom) { itemKey = turnedFrom; turnedFrom = null; }     // he meant this corner all along
      const c = viewer.mouseEventToCoords(ev);
      addVertex(c[0], c[1]);
    }
  }, true);

  // ---- drawing
  let dirty = true, lastView = '';
  function sizeCanvas(c, w, h) {
    const r = window.devicePixelRatio || 1;
    if (c.width !== Math.round(w * r) || c.height !== Math.round(h * r)) {
      c.width = Math.round(w * r);
      c.height = Math.round(h * r);
      c.style.width = w + 'px';
      c.style.height = h + 'px';
    }
    const g = c.getContext('2d');
    g.setTransform(r, 0, 0, r, 0, 0);
    g.clearRect(0, 0, w, h);
    g.lineJoin = 'round';
    return g;
  }
  function stroke(g, pts, colour, width, dash) {
    g.beginPath();
    let pen = false;
    for (const q of pts) {
      if (!q || Math.abs(q[0]) > 1e5 || Math.abs(q[1]) > 1e5) { pen = false; continue; }
      if (pen) g.lineTo(q[0], q[1]);
      else g.moveTo(q[0], q[1]);
      pen = true;
    }
    // a dark casing under every line, so it reads on paint and asphalt and not by colour alone
    for (const [c, w] of [['rgba(0,0,0,.65)', width + 2.5], [colour, width]]) {
      g.setLineDash(dash || []);
      g.strokeStyle = c;
      g.lineWidth = w;
      g.stroke();
    }
    g.setLineDash([]);
  }
  function tag(g, text, at, colour) {
    if (!at) return;
    g.font = '700 13px system-ui, sans-serif';
    const w = g.measureText(text).width + 8;
    g.fillStyle = 'rgba(0,0,0,.8)';
    g.fillRect(at[0] - w / 2, at[1] - 26, w, 17);
    g.fillStyle = colour;
    g.textAlign = 'center';
    g.fillText(text, at[0], at[1] - 13);
  }
  /** Everything drawn, once: rings {pts, colour, width, dash, label, handles} and dots. Used by both canvases. */
  function shapes() {
    const p = pano(), out = {rings: [], dots: []};
    for (const it of items()) {
      const open = it.status === 'undecided', now = it.key === itemKey;
      if (it.kind === 'proposal' && open) {
        const redraw = p.draft && p.draft.key === it.key;
        out.rings.push({ring: it.vertices, colour: redraw ? '#c9b458' : '#ffe14d', width: now && !redraw ? 3.5 : 1.75,
                        dash: [9, 6], label: it.label});
      }
      const mark = it.seed && cpano().seeds.find((s) => s.id === it.seed);
      if (mark) out.dots.push({x: mark.x, y: mark.y, label: it.kind === 'seed' && open ? it.label : '', open, now});
      if (it.status === 'too_far' || it.status === 'rejected' || it.status === 'withdrawn') {
        out.dots.push({x: it.x, y: it.y, label: it.label + (it.status === 'too_far' ? ' too far' : ' none'), open: false, now});
      }
    }
    for (const q of p.polygons) {
      const sel = q.id === selected;
      const ring = drag && drag.id === q.id && drag.xy ? q.vertices.map((v, i) => (i === drag.index ? drag.xy : v)) : q.vertices;
      out.rings.push({ring, colour: '#4dffb8', width: sel ? 4 : 2.25, label: q.id.slice(1), handles: sel ? ring : null});
    }
    return out;
  }
  function drawView() {
    const v = viewNow(), g = sizeCanvas(over, v.width, v.height), sh = shapes();
    if (cfg.scope === 'within_gate') {
      const pts = [];
      for (let yaw = -180; yaw <= 180; yaw += 1) pts.push(ogProject(-cfg.rangeGateDeg, yaw, v));
      g.beginPath();
      let pen = false;
      for (const q of pts) {
        if (q && Math.abs(q[0]) < 1e5) { if (pen) g.lineTo(q[0], q[1]); else g.moveTo(q[0], q[1]); pen = true; } else pen = false;
      }
      g.strokeStyle = 'rgba(255,255,255,.55)';
      g.lineWidth = 1;
      g.stroke();
      const at = pts.find((q) => q && q[0] > 12 && q[0] < v.width && q[1] > 0 && q[1] < v.height);
      if (at) {
        g.font = '12px system-ui, sans-serif';
        g.textAlign = 'left';
        g.fillStyle = 'rgba(0,0,0,.6)';
        g.fillRect(at[0], at[1] - 18, 26, 15);
        g.fillStyle = '#fff';
        g.fillText('far', at[0] + 5, at[1] - 6);
      }
    }
    for (const r of sh.rings) {
      const pts = ogDensify(r.ring).map((q) => screen(q[0], q[1], v));
      stroke(g, pts, r.colour, r.width, r.dash);
      const seen = pts.filter((q) => q && q[0] > 0 && q[0] < v.width && q[1] > 24 && q[1] < v.height);
      tag(g, r.label, seen.sort((a, b) => a[1] - b[1])[0], r.colour);
      for (const h of r.handles || []) handle(g, screen(h[0], h[1], v), 9);
    }
    for (const d of sh.dots) {
      const at = screen(d.x, d.y, v);
      if (!at) continue;
      dot(g, at, d);
      if (d.label) tag(g, d.label, [at[0], at[1] - 6], d.open ? '#ff8ac2' : '#ddd');
    }
    const draft = pano().draft;
    if (draft) {
      const pts = draft.vertices.map((q) => screen(q[0], q[1], v));
      const live = mouse && !panMode ? [[mouse.x, mouse.y]] : [];
      if (pts.length) stroke(g, pts.concat(live), '#fff', 2.5);
      pts.forEach((q, i) => handle(g, q, i === 0 && pts.length >= 3 ? 13 : 8));
    }
  }
  function handle(g, at, size) {
    if (!at) return;
    g.fillStyle = '#fff';
    g.strokeStyle = '#000';
    g.lineWidth = 1.5;
    g.beginPath();
    g.rect(at[0] - size / 2, at[1] - size / 2, size, size);
    g.fill();
    g.stroke();
  }
  function dot(g, at, d) {
    g.lineWidth = 2;
    g.beginPath();
    g.arc(at[0], at[1], d.now ? 9 : 7, 0, 2 * Math.PI);
    g.strokeStyle = '#000';
    g.lineWidth = 4;
    g.stroke();
    g.strokeStyle = d.open ? '#ff2d95' : '#bbb';
    g.lineWidth = 2;
    g.stroke();
    g.beginPath();
    g.arc(at[0], at[1], 2.5, 0, 2 * Math.PI);
    g.fillStyle = d.open ? '#ff2d95' : '#bbb';
    g.fill();
  }
  function drawStrip() {
    const w = $('og-strip').clientWidth, h = $('og-strip').clientHeight;
    if (!w || !h) return;
    const g = sizeCanvas(stripC, w, h), sh = shapes();
    const d = pano().draft;
    const lines = sh.rings.map((r) => Object.assign({pts: ogDensify(r.ring)}, r));
    if (d && d.vertices.length) lines.push({pts: d.vertices, colour: '#fff', width: 2});
    for (const r of lines) {
      for (const k of [-1, 0, 1]) stroke(g, r.pts.map((q) => [(q[0] + k) * w, q[1] * h]), r.colour, Math.min(2, r.width), r.dash && [5, 3]);
    }
    for (const q of sh.dots) dot(g, [q.x * w, q.y * h], q);
  }
  function frame() {
    requestAnimationFrame(frame);
    if (!viewer || !ready) return;
    const v = viewNow(), k = [v.pitch, v.yaw, v.hfov, v.width, v.height, window.devicePixelRatio].join();
    if (flight.active && performance.now() - flight.startedAt > (still ? 0 : OG_FLIGHT_MS)) {
      flight.still = k === lastView ? flight.still + 1 : 0;
      if (flight.still >= 2) endFlight();
    }
    if (arriving && !locked()) arriving = false;
    if (waiting && !locked()) announce('Ready. Press it again.');
    if (dirty) drawStrip();
    if (dirty || k !== lastView) drawView();
    dirty = false;
    lastView = k;
  }

  // ---- text beside the picture
  const STATUS = {undecided: 'to decide', accepted: 'accepted', replaced: 'redrawn', rejected: 'no crosswalk',
                  too_far: 'too far', outlined: 'outlined', withdrawn: 'no crosswalk'};
  function button(attrs, text) {
    const b = document.createElement('button');
    b.type = 'button';
    for (const [k, v] of Object.entries(attrs)) b.setAttribute(k, v);
    b.textContent = text;
    return b;
  }
  function paint() {
    if (!current) return;
    dirty = true;
    let n = 0;
    for (const id of order) {
      const p = ogPano(state, id), left = ogUndecidedItems(byId.get(id), p).length;
      if (p.done) n += 1;
      const b = $('li-' + id);
      b.classList.toggle('og-isdone', p.done);
      b.setAttribute('aria-current', String(id === current));
      $('lic-' + id).textContent = (p.done ? 'done, ' : '') + `${p.polygons.length} outlined` +
        (left ? `, ${left} to decide` : '') + (p.draft ? ', one unfinished' : '') + (p.note ? ', note' : '');
    }
    $('og-progress').textContent = `${n} of ${order.length} panoramas done`;
    const p = pano(), all = items(), it = openItem(), left = all.filter((q) => q.status === 'undecided').length;
    const now = $('og-now');
    if (p.draft) {
      const of = all.find((q) => q.key === p.draft.key);
      now.textContent = `Drawing${of ? ' for ' + of.label : ''}: ${p.draft.vertices.length} corners. Click the first corner, ` +
        'double-click or press c to close; Esc drops it.';
    } else if (it) {
      now.textContent = `${it.label}: ` + (it.kind === 'proposal' ? 'is the dashed shape one crosswalk? Enter keeps it.'
        : 'your earlier mark, with no shape. Click the corners of its crosswalk.') + ` ${left} to decide here.`;
    } else if (left) now.textContent = `${left} to decide here: n goes to the next.`;
    else now.textContent = p.done ? 'Done. ] goes to the next panorama.' :
      'Nothing left to decide. Look round for a crosswalk with no outline, click its corners, then Shift+D.';
    for (const [id, on] of [['accept', it && it.kind === 'proposal'], ['reject', it], ['replace', it], ['toofar', it], ['same', it && p.polygons.length]]) {
      $('og-b-' + id).disabled = !on || !!p.draft;
    }
    $('og-b-next').disabled = !left || !!p.draft;
    $('og-b-close').disabled = !(p.draft && p.draft.vertices.length >= 3);
    $('og-b-unvertex').disabled = $('og-b-cancel').disabled = !p.draft;
    $('og-b-delete').disabled = !selected || !!p.draft;
    $('og-b-undo').disabled = !undo.length;
    const sel = selected && polygon(selected);
    const on = p.draft ? p.draft.flags : sel ? sel.flags : it ? itemFlags : null;
    OG_FLAGS.forEach((f, i) => {
      $('og-b-flag' + i).disabled = !on;
      $('og-b-flag' + i).setAttribute('aria-pressed', String(!!on && on.includes(f)));
    });
    $('og-flag-of').textContent = p.draft ? 'the outline in progress' : sel ? `outline ${sel.id.slice(1)}` : it ? it.label : 'nothing selected';
    $('og-done').checked = p.done;
    const list = $('og-items'), focus = document.activeElement && document.activeElement.dataset && document.activeElement.dataset.go;
    list.textContent = '';
    for (const q of p.polygons) {
      const li = document.createElement('li');
      li.appendChild(button({'data-go': q.id, 'aria-pressed': String(q.id === selected)},
        `Outline ${q.id.slice(1)}: ${q.vertices.length} corners${q.flags.length ? ', ' + q.flags.join(', ') : ''}`));
      list.appendChild(li);
    }
    for (const q of all) {
      if (q.polygon_id) continue;
      const li = document.createElement('li');
      li.appendChild(button({'data-go': q.key, 'aria-pressed': String(q.key === itemKey)},
        `${q.label}, ${q.kind === 'proposal' ? 'suggested shape' : 'earlier mark'}: ${STATUS[q.status]}`));
      if (q.status !== 'undecided') li.appendChild(button({'data-reopen': q.key}, `Decide ${q.label} again`));
      list.appendChild(li);
    }
    if (!list.children.length) list.textContent = 'No outlines yet.';
    if (focus) { const b = [...list.querySelectorAll('[data-go]')].find((e) => e.dataset.go === focus); if (b) b.focus(); }
    if (document.activeElement !== $('og-note')) $('og-note').value = p.note;
    if (document.activeElement !== $('og-summary')) $('og-summary').value = state.review_notes.summary;
  }
  $('og-items').addEventListener('click', (ev) => {
    const b = ev.target.closest('button');
    if (!b) return;
    if (pano().draft) { announce(OG_BUSY); return; }
    if (b.dataset.reopen) {
      if (act({type: 'reopen', key: b.dataset.reopen}).ok) goTo(items().find((q) => q.key === b.dataset.reopen));
      return;
    }
    const q = polygon(b.dataset.go);
    if (q) {
      selected = q.id;
      itemKey = null;
      fly(ogFitView(q.vertices, aspect()));
      paint();
    } else goTo(items().find((i) => i.key === b.dataset.go));
  });
  $('og-note').addEventListener('input', (ev) => {
    const text = ev.target.value;    // before a catch-up repaints the box
    catchUp();
    state = ogApply(state, {type: 'note', id: current, text}, cfg).state;
    save();
    paint();
  });
  $('og-summary').addEventListener('input', (ev) => {
    const text = ev.target.value;
    catchUp();
    state = ogApply(state, {type: 'summary', text}, cfg).state;
    save();
  });

  // ---- loading
  let pannellumP = null;
  function loadPannellum() {
    if (window.pannellum) return Promise.resolve();
    if (!pannellumP) {
      pannellumP = new Promise((resolve, reject) => {
        const css = document.createElement('link');
        Object.assign(css, {rel: 'stylesheet', href: cfg.pannellum + '.css', integrity: cfg.sri.css, crossOrigin: 'anonymous'});
        document.head.appendChild(css);
        const sc = document.createElement('script');
        Object.assign(sc, {src: cfg.pannellum + '.js', integrity: cfg.sri.js, crossOrigin: 'anonymous'});
        sc.onload = () => (window.pannellum ? resolve() : reject(new Error('the viewer library did not start')));
        sc.onerror = () => { pannellumP = null; reject(new Error('the viewer library could not load (offline?)')); };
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
    catchUp();
    flushTime();
    if (current && current !== id) save();
    current = id;
    ready = false;
    arriving = true;
    turnedFrom = null;
    flight = {active: true, endedAt: 0, startedAt: Infinity, still: 0};
    itemKey = selected = drag = down = null;
    itemFlags = [];
    lastInput = Date.now();
    $('og-title').textContent = byId.get(id).label;
    $('og-status').textContent = 'Loading the panorama...';
    paint();
    Promise.all([loadPannellum(), loadPano(id)]).then(([, src]) => {
      if (current !== id) return;
      if (viewer) { viewer.destroy(); viewer = null; }
      $('og-strip-img').src = src;
      const v = window.pannellum.viewer('og-viewer', Object.assign({type: 'equirectangular', panorama: src, autoLoad: true,
        haov: 360, vaov: 180, minHfov: OG_MIN_HFOV, showFullscreenCtrl: false, disableKeyboardCtrl: true,
        doubleClickZoom: false, mouseZoom: true, compass: false}, OG_OPENING));
      viewer = v;
      window.ogViewer = v;
      v.on('load', () => {
        if (viewer !== v) return;
        ready = true;
        if (!waiting) $('og-status').textContent = '';
        act({type: 'open'}, false);
        lastInput = Date.now();
        vEl.focus();
        const p = pano();
        if (p.draft) {
          itemKey = p.draft.key;
          fly(p.draft.vertices.length ? ogFitView(p.draft.vertices, aspect()) : OG_OPENING);
          announce('An outline was in progress here: go on, or Esc drops it.');
          paint();
        } else if (!goNext(true)) endFlight();
        const next = order[order.indexOf(id) + 1];
        if (next) loadPano(next).catch(() => {});
      });
      v.on('error', (m) => { if (viewer === v) $('og-status').textContent = 'Could not show this panorama: ' + m; });
    }).catch((e) => { if (current === id) $('og-status').textContent = 'Could not show this panorama: ' + e.message; });
  }
  function step(d) {
    const next = order[order.indexOf(current) + d];
    if (next) {
      show(next);
      $('og-title').scrollIntoView({block: 'start'});
    } else announce(d > 0 ? 'This is the last panorama. Export when every one is done.' : 'This is the first panorama.');
  }
  for (const p of cfg.panos) {
    const li = document.createElement('li'), b = button({id: 'li-' + p.id, 'data-id': p.id}, p.label);
    const sm = document.createElement('small');
    sm.id = 'lic-' + p.id;
    b.append(document.createElement('br'), sm);
    li.appendChild(b);
    $('og-list').appendChild(li);
  }
  $('og-list').addEventListener('click', (ev) => {
    const b = ev.target.closest('button[data-id]');
    if (b && b.dataset.id !== current) show(b.dataset.id);
  });
  $('og-strip-img').addEventListener('load', () => { dirty = true; });
  window.addEventListener('resize', () => { dirty = true; });

  // ---- export, import, other tabs
  $('og-export').addEventListener('click', () => {
    catchUp();
    flushTime();
    save();
    const now = Date.now(), out = ogExport(state, cfg, now);
    const url = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1) + '\n'], {type: 'application/json'}));
    const a = document.createElement('a');
    a.href = url;
    a.download = ogExportName(cfg, now);
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    announce(out.complete ? 'Exported: every panorama is done.' : `Exported; ${out.n_panos - out.n_done} panoramas are not done yet.`);
  });
  $('og-import').addEventListener('change', (ev) => {
    const f = ev.target.files && ev.target.files[0];
    if (!f) return;
    f.text().then((text) => {
      const got = ogImport(JSON.parse(text), cfg);
      if (!window.confirm('Replace the work in this browser with the work in that file?' +
                          (got.warnings.length ? '\nNote: ' + got.warnings.join('; ') + '.' : ''))) return;
      catchUp();
      if (writable) {
        try { storage.setItem(`${ogKey(cfg)}:before-import-${Date.now()}`, JSON.stringify(state)); } catch (e) { /* the file itself is safe */ }
      }
      state = got.state;
      undo = [];
      unsavedMs = 0;
      save();
      banner(got.warnings.length ? 'Loaded; ' + got.warnings.join('; ') + '. Everything in it was kept.' : '', false);
      show(current);
    }).catch((e) => banner('Could not load that file: ' + e.message, true));
    ev.target.value = '';
  });
  window.addEventListener('storage', (ev) => { if (ev.key === ogKey(cfg)) catchUp(); });

  if (storage) {
    const got = ogLoad(storage, cfg, Date.now());
    state = got.state;
    writable = got.writable;
    if (writable) seen = storage.getItem(ogKey(cfg));
    banner(got.msg, got.error);
  } else banner('This browser will not save work on this page: export before you close it.', true);
  if (Object.values(state.panos).some((p) => p.polygons.length || p.done)) $('og-rubric').open = false;   // he has read it
  if (cfg.scope !== 'within_gate') $('og-b-toofar').hidden = true;
  show(order.find((id) => !ogPano(state, id).done) || order[0]);
  requestAnimationFrame(frame);
}

if (typeof module !== 'undefined') {
  module.exports = {ogNewer, ogClick, ogInView, OG_FLAGS, OG_INPUT_LOCK_MS, OG_UNDO_MAX, ogToXY, ogFromXY, ogUnwrap, ogDensify, ogPointInPolygon,
                    ogSelfIntersects, ogReorderConvex, ogProject, ogFitView, ogFitPoint, ogInitState, ogItems,
                    ogUndecidedItems, ogActiveMs, ogApply, ogSnapshot, ogRestore, ogLocked, ogKeyAction, ogSpacePans,
                    ogKey, ogLoad, ogSave, ogDrift, ogExport, ogImport, ogExportName};
}
