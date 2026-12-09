"""Validate and score the corner present/absent gallery (RampNet#243).

Reads a bundle written by scripts/corner_gallery.py (items.jsonl, snapshot.json) and every
``verdicts__<rater>.json`` beside it. CPU only, stdlib only, no network.

Scoring reads each unit's **blind** verdicts (those given before the city inventory was
shown), from every unit that has them: a unit completed once and then reopened keeps its
blind verdicts and is scored on them. The final verdicts are reported beside them as a
sensitivity read, from complete units only. Unit outcome, from the corner verdicts:

  present        at least one corner rated present
  absent         every corner rated absent
  undetermined   no corner present and at least one can't tell

Reported per rater:

  na_noramp      the share of the sampled `NA`-no-`RAMPTYPE` absent units the rater confirms
                 as no ramp = absent / (absent + present), Wilson 95%; undetermined units
                 are counted and left out of that share, and a conservative share (absent /
                 all complete) is printed beside it. Also the corner-level read at the
                 corners holding the `NA` points, with the kind of absence (blind
                 reasons only; reasons added after the reveal on their own row).
  false_absence  each of the 35 units as one of
                   miss_at_inventory_corner   a corner holding an `Available` point is present
                   miss_elsewhere             no such corner present, another corner present
                   artifact_built_after_imagery  no corner present; every inventory corner
                                              absent; every `Available` point there has an
                                              INSTDATE (month) later than the newest crop
                                              SHOWN at its corner (the imagery the rater
                                              judged; since review B1 the build always shows
                                              the newest capture in the candidate pool, and
                                              each corner's `newest_available` is reported
                                              beside it in `dating`)
                   artifact_inventory_or_geometry  no corner present; every inventory corner
                                              absent; otherwise
                   undetermined               no corner present; an inventory corner can't tell
                 real misses = the two miss_*; artifacts = the two artifact_*.
  clean          control agreement: the share of the control units rated absent at every
                 corner (absent / (absent + present)), Wilson 95%; corner level beside it.
  stratified     a descriptive estimate of absence precision against the rater over the
                 sampled strata (weights = population sizes), with the units outside every
                 stratum (the 9 non-target false absences and 2 'other' units) named.

Given two raters (--a / --b), corner-level agreement on the blind verdicts (percent and
Cohen's kappa over the three values) and unit-outcome agreement.

Before scoring, each verdicts file is compared with its committed version (``git show
HEAD:...``): a blind read frozen in HEAD that the working file has lost or changed refuses the
run (exit 2, nothing written) unless ``--allow-blind-change`` is given. The usual cause is an
Export from a stale page (rendered from an older verdicts file); re-render, reload and export
again (PR #141 final review SF1).

    python scripts/corner_gallery_score.py runs/vancouver/corner_gallery243
    python scripts/corner_gallery_score.py runs/vancouver/corner_gallery243 --a jonf --b jonf-retest
"""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SCHEMA = 'sidewalk-auto-labeler.corner_gallery/1'
RUBRIC_VERSION = 1                     # gallery 243's rubric (this scorer's three parts)
#: every rubric version a verdicts file may carry: v1 (gallery 243, the #169 pilot bundle) and v2
#: (the #169 split-wide bundle, corner_gallery.RUBRIC_V2). A file must carry its bundle's version.
RUBRIC_VERSIONS = (1, 2)
VERDICTS = ('present', 'absent', 'cant_tell')
ABSENT_KINDS = ('curb_no_ramp', 'no_sidewalk')
OUTCOMES = ('present', 'absent', 'undetermined')
FA_CLASSES = ('miss_at_inventory_corner', 'miss_elsewhere', 'artifact_built_after_imagery',
              'artifact_inventory_or_geometry', 'undetermined')
#: units called absent in the merged build that belong to no sampled stratum (amendment A8:
#: 1,323 absent = 333 clean + 944 NA-only + 44 with an Available point + 2 other)
ABSENT_TOTAL = 1323


def wilson(k, n, z=1.96):
    """Wilson score interval; None when n == 0.

    >>> [round(x, 3) for x in wilson(9, 10)]
    [0.596, 0.982]
    """
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def share(k, n):
    ci = wilson(k, n)
    return {'k': k, 'n': n, 'share': round(k / n, 4) if n else None,
            'ci95': [round(ci[0], 4), round(ci[1], 4)] if ci else None}


def fmt(s):
    if not s['n']:
        return f"{s['k']}/0"
    return f"{s['k']}/{s['n']} = {s['share']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"


# ----------------------------------------------------------------------------- loading

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bundle(bundle):
    """(snapshot, items, {rater: verdicts}). Raters come from ``verdicts__<rater>.json``."""
    d = Path(bundle)
    snapshot = json.loads((d / 'snapshot.json').read_text(encoding='utf-8'))
    items = [json.loads(x) for x in (d / 'items.jsonl').read_text(encoding='utf-8').splitlines()
             if x.strip()]
    files = {}
    for p in sorted(d.glob('verdicts__*.json')):
        files[p.name[len('verdicts__'):-len('.json')]] = json.loads(p.read_text(encoding='utf-8'))
    return snapshot, items, files


# --------------------------------------------------------------- live imagery (review S2)
# The page's look-around links open live Google / Project Sidewalk imagery, which neither
# images.sha256 pins nor the crops' capture dates describe. Since PR #141 review S2 the page
# records `used_live_imagery` per unit. Units rated before the flag existed are recorded by
# hand in a committed sidecar, live_imagery__<rater>.json, derived ONLY from the rater's unit
# notes (each entry quotes the note it rests on); the verdicts file itself is never edited.
LIVE_SCHEMA = 'sidewalk-auto-labeler.corner_gallery.live_imagery/1'


def live_sidecar_name(rater):
    return f'live_imagery__{rater}.json'


def load_live_sidecar(bundle, rater):
    p = Path(bundle) / live_sidecar_name(rater)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def validate_live_sidecar(side, verdicts, items_sha):
    """Every reason the sidecar cannot be used, as strings: wrong schema, rater or item list,
    a unit the verdicts file does not hold, or a quote the unit's note no longer contains."""
    problems = []
    if side.get('schema') != LIVE_SCHEMA:
        problems.append(f"{live_sidecar_name(verdicts.get('rater'))}: schema {side.get('schema')!r}")
    if side.get('items_sha256') != items_sha:
        problems.append(f"{live_sidecar_name(verdicts.get('rater'))}: items_sha256 is not the bundle's")
    if side.get('rater') != verdicts.get('rater'):
        problems.append(f"{live_sidecar_name(verdicts.get('rater'))}: rater {side.get('rater')!r}")
    units = verdicts.get('units') or {}
    for uid, e in sorted((side.get('units') or {}).items()):
        if uid not in units:
            problems.append(f'live imagery sidecar: {uid} is not rated in the verdicts file')
            continue
        if e.get('used_live_imagery') is not True:
            problems.append(f'live imagery sidecar: {uid} used_live_imagery is not true')
        q = e.get('note_quote')
        if not q or q not in (units[uid].get('note') or ''):
            problems.append(f'live imagery sidecar: {uid} quotes {q!r}, which its note does not '
                            f'contain')
    return problems


def live_units(verdicts, side=None):
    """Units rated with live imagery: the page's flag, or the hand-recorded sidecar."""
    out = {u for u, e in (verdicts.get('units') or {}).items() if (e or {}).get('used_live_imagery')}
    return sorted(out | set((side or {}).get('units') or {}))


# -------------------------------------------------------------------------- validation

def _check_corner_map(cid, what, m, keys, problems, need_all, allowed=frozenset()):
    """allowed: the bundle's tag ids (#184); empty for a bundle without tags, so any tag is
    refused there. `tags` is optional per corner; when present it is a non-empty sorted list
    of unique strings (the page omits an empty list and writes nothing else, and
    blind_regressions compares raw dicts)."""
    if not isinstance(m, dict):
        problems.append(f'{cid}: {what} is not an object')
        return
    for k in sorted(set(m) - keys):
        problems.append(f'{cid}: {what} names corner {k}, which the unit does not have')
    for k in sorted(keys - set(m)):
        problems.append(f'{cid}: {what} lacks corner {k}')
    for k, e in sorted(m.items()):
        if not isinstance(e, dict):
            problems.append(f'{cid}: {what} corner {k} is not an object')
            continue
        v, ak = e.get('verdict'), e.get('absent_kind')
        if v is not None and v not in VERDICTS:
            problems.append(f'{cid}: {what} corner {k} verdict {v!r}')
        if need_all and v is None:
            problems.append(f'{cid}: {what} corner {k} has no verdict')
        if ak is not None and ak not in ABSENT_KINDS:
            problems.append(f'{cid}: {what} corner {k} absent_kind {ak!r}')
        if ak is not None and v != 'absent':
            problems.append(f'{cid}: {what} corner {k} has absent_kind with verdict {v!r}')
        if 'tags' in e:
            t = e['tags']
            if not isinstance(t, list) or not all(isinstance(x, str) for x in t):
                problems.append(f'{cid}: {what} corner {k} tags {t!r} is not a list of strings')
                continue
            if not t:
                problems.append(f'{cid}: {what} corner {k} tags is an empty list (the page omits '
                                f'the key)')
            if t != sorted(set(t)):
                problems.append(f'{cid}: {what} corner {k} tags {t!r} are not sorted and unique')
            for x in sorted(set(t) - allowed):
                problems.append(f"{cid}: {what} corner {k} tag {x!r} is not in the bundle's tag set")


def _verdicts(m):
    return {k: (e or {}).get('verdict') for k, e in m.items()}


def verdict_edited(u):
    """Whether a verdict (not just a reason) changed after the reveal. Measured from the
    data, not the flag: exports made before kinds_after_inventory existed flagged a
    reasons-only change as edited_after_inventory."""
    b, c = u.get('blind'), u.get('corners')
    return isinstance(b, dict) and isinstance(c, dict) and _verdicts(b) != _verdicts(c)


def _norm(m):
    return {k: ((e or {}).get('verdict'), (e or {}).get('absent_kind')) for k, e in m.items()}


def _tags(m):
    """{corner: its tags as a sorted list} (an absent `tags` key is no tags); malformed values
    are kept as they are, so they compare unequal and are reported by _check_corner_map."""
    out = {}
    for k, e in m.items():
        t = (e.get('tags') if isinstance(e, dict) else None) or []
        out[k] = sorted(set(t)) if isinstance(t, list) and all(isinstance(x, str) for x in t) \
            else repr(t)
    return out


def validate(verdicts, items, items_sha, rubric=None, rubric_version=None, tag_set=None,
             tag_set_version=None):
    """Every reason the file cannot be scored, as strings (empty = valid). rubric: the bundle's
    rubric text (snapshot.json); when given, the file's rubric must be that exact text, so an
    edit to the rubric without a version bump cannot mix two definitions silently.
    rubric_version: the bundle's (snapshot.json `rubric_version`; a bundle without one is v1);
    the file must carry it. Any of RUBRIC_VERSIONS is accepted, never another.

    tag_set / tag_set_version: the bundle's (snapshot.json `tag_set` / `tag_set_version`, #184).
    Unlike rubric=None, which skips the rubric check, None here means the bundle HAS no tags,
    so a file that names a tag set or carries any tag is refused (review S6). A bundle with a
    tag set requires the file to carry the same version and the same list, as for the rubric
    (review M3): an export from a page rendered without the tag set is refused rather than read
    as "no tags". Files for bundles without tags (gallery 243, #169) are unaffected."""
    problems = []
    if verdicts.get('schema') != SCHEMA:
        problems.append(f"schema {verdicts.get('schema')!r}, expected {SCHEMA!r}")
    if verdicts.get('items_sha256') != items_sha:
        problems.append(f"items_sha256 {str(verdicts.get('items_sha256'))[:12]} is not the "
                        f'bundle\'s {items_sha[:12]}')
    want_v = RUBRIC_VERSION if rubric_version is None else rubric_version
    got_v = verdicts.get('rubric_version')
    if got_v not in RUBRIC_VERSIONS or got_v != want_v:
        problems.append(f"rubric_version {got_v!r}, expected {want_v} (the bundle's)")
    if not isinstance(verdicts.get('rubric'), str) or not verdicts['rubric'].strip():
        problems.append('the rubric text is missing (it travels in the verdicts file)')
    elif rubric is not None and verdicts['rubric'] != rubric:
        problems.append('the rubric text differs from the bundle rubric (snapshot.json): the page '
                        'was rendered with another rubric')
    if not isinstance(verdicts.get('rater'), str) or not re.fullmatch(r'[A-Za-z0-9_.-]+',
                                                                     verdicts.get('rater') or ''):
        problems.append(f"rater {verdicts.get('rater')!r}")
    got_t = verdicts.get('tag_set_version')
    if tag_set_version is None:
        if got_t is not None:
            problems.append(f'tag_set_version {got_t!r}, but the bundle has no tag set')
        elif 'tag_set' in verdicts:
            problems.append('the file carries a tag_set, but the bundle has no tag set')
        allowed = frozenset()
    else:
        # True == 1 and 1.0 == 1 in Python: the version must be an int, as tag_set_for requires
        if got_t != tag_set_version or isinstance(got_t, bool) or not isinstance(got_t, int):
            problems.append(f"tag_set_version {got_t!r}, expected {tag_set_version} (the bundle's)")
        elif verdicts.get('tag_set') != tag_set:
            problems.append("the tag set differs from the bundle's (snapshot.json): the page was "
                            'rendered with another tag set')
        # a malformed snapshot set (check_bundle passes it after recording tag_set_for's
        # refusal) must not crash here: entries that are not {'id': ...} allow nothing
        allowed = frozenset(t['id'] for t in (tag_set if isinstance(tag_set, list) else ())
                            if isinstance(t, dict) and isinstance(t.get('id'), str))
    pre = verdicts.get('prefilled_from_sha256')
    if pre is not None and not (isinstance(pre, str) and re.fullmatch(r'[0-9a-f]{64}', pre)):
        problems.append(f'prefilled_from_sha256 {pre!r} is not a sha256')
    by_id = {i['unit']: i for i in items}
    for cid, u in sorted((verdicts.get('units') or {}).items()):
        it = by_id.get(cid)
        if it is None:
            problems.append(f'{cid}: not a unit of this bundle')
            continue
        keys = {str(c['corner']) for c in it['corners']}
        complete = u.get('complete')
        for flag in ('complete', 'inventory_seen', 'edited_after_inventory', 'kinds_after_inventory',
                     'tags_after_inventory', 'used_live_imagery'):
            if flag in u and not isinstance(u[flag], bool):
                problems.append(f'{cid}: {flag} {u[flag]!r} is not a boolean')
        _check_corner_map(cid, 'corners', u.get('corners'), keys, problems, bool(complete), allowed)
        if u.get('blind') is not None:
            _check_corner_map(cid, 'blind', u['blind'], keys, problems, True, allowed)
        if complete and u.get('blind') is None:
            problems.append(f'{cid}: complete with no blind verdicts')
        if complete and not u.get('inventory_seen'):
            problems.append(f'{cid}: complete but inventory_seen is false')
        if u.get('edited_after_inventory') and not u.get('inventory_seen'):
            problems.append(f'{cid}: edited_after_inventory without inventory_seen')
        if u.get('tags_after_inventory') and not u.get('inventory_seen'):
            problems.append(f'{cid}: tags_after_inventory without inventory_seen')
        if u.get('tags_after_inventory') and tag_set_version is None:
            problems.append(f'{cid}: tags_after_inventory is true, but the bundle has no tag set')
        # the page freezes blind at the first completion and flags any later edit, so final
        # verdicts that differ from blind without the flag mean the file was altered. A
        # reasons-only change (absent_kind) carries its own flag, kinds_after_inventory.
        b, c = u.get('blind'), u.get('corners')
        if isinstance(b, dict) and isinstance(c, dict) and not u.get('edited_after_inventory'):
            if _verdicts(b) != _verdicts(c):
                problems.append(f'{cid}: final verdicts differ from blind but '
                                f'edited_after_inventory is false')
            elif _norm(b) != _norm(c) and not u.get('kinds_after_inventory'):
                problems.append(f'{cid}: absence reasons differ from blind but '
                                f'kinds_after_inventory is false')
        # tags are frozen into blind with the verdicts and flagged on their own (#184)
        if isinstance(b, dict) and isinstance(c, dict) and not u.get('tags_after_inventory') \
                and _tags(b) != _tags(c):
            problems.append(f'{cid}: tags differ from blind but tags_after_inventory is false')
        e = u.get('elapsed_s', 0)
        if not isinstance(e, (int, float)) or e < 0:
            problems.append(f'{cid}: elapsed_s {e!r}')
    return problems


# ------------------------------------------------- frozen blind reads vs HEAD (review SF1)
# The page knows the committed file only through what `render` embedded, so a page rendered
# from an older verdicts file (a tab left open across a machine switch, or index.html reopened
# after a pull without re-rendering) exports without the units rated elsewhere since. validate()
# cannot see that: a file that lost units is still a valid, smaller file. The guard compares the
# working file with HEAD's.

def blind_regressions(old, new):
    """Every blind read frozen in ``old`` (the committed verdicts file) that ``new`` lost or
    changed, as strings (empty = none). Units added in ``new``, final verdicts edited after the
    reveal, and drafts (no blind read) are not regressions.

        >>> old = {'units': {'u1': {'blind': {'0': {'verdict': 'absent'}}}}}
        >>> blind_regressions(old, {'units': {}})
        ['u1: missing (its blind read is frozen in HEAD)']
    """
    out = []
    new_units = (new or {}).get('units') or {}
    for uid, e in sorted(((old or {}).get('units') or {}).items()):
        b = (e or {}).get('blind')
        if b is None:
            continue
        if uid not in new_units:
            out.append(f'{uid}: missing (its blind read is frozen in HEAD)')
        elif (new_units[uid] or {}).get('blind') is None:
            out.append(f'{uid}: its blind read was removed')
        elif new_units[uid]['blind'] != b:
            out.append(f'{uid}: its blind read differs from the one frozen in HEAD')
    return out


def head_bytes(path):
    """(bytes, None) for ``path`` as committed at HEAD, else (None, why): not a git checkout
    (or git missing), no commit yet, or the file is not in HEAD yet (its first commit)."""
    path = Path(path)

    def git(*a):
        return subprocess.run(['git', '-C', str(path.parent), *a], capture_output=True)
    try:
        r = git('rev-parse', '--is-inside-work-tree')
    except OSError as e:
        return None, f'git is not runnable ({e})'
    if r.returncode != 0 or r.stdout.strip() != b'true':
        return None, 'not a git checkout'
    if git('rev-parse', '--verify', '-q', 'HEAD').returncode != 0:
        return None, 'the checkout has no commit yet'
    r = git('show', f'HEAD:./{path.name}')
    if r.returncode != 0:
        return None, 'not in HEAD yet (first commit)'
    return r.stdout, None


def check_against_head(path, verdicts):
    """(lost, notes) for one verdicts file: ``lost`` are blind_regressions against HEAD's
    copy; ``notes`` explain a skipped comparison, or say the export came from a stale page."""
    name = Path(path).name
    old_b, why = head_bytes(path)
    if old_b is None:
        return [], [f'{name}: {why}; no committed blind reads to compare against']
    if old_b == Path(path).read_bytes():
        return [], []
    try:
        old = json.loads(old_b.decode('utf-8'))
    except ValueError as e:
        return [], [f'{name}: the HEAD copy does not parse ({e}); not compared']
    lost = blind_regressions(old, verdicts)
    notes = []
    if lost:
        pre, head_sha = verdicts.get('prefilled_from_sha256'), hashlib.sha256(old_b).hexdigest()
        if 'prefilled_from_sha256' not in verdicts:
            notes.append('the export does not say which file its page was rendered from (a page '
                         'rendered before prefilled_from_sha256 existed): treat it as stale')
        elif pre != head_sha:
            notes.append(f"this export came from a STALE page: it was rendered from "
                         f"{'no verdicts file' if pre is None else str(pre)[:12]}, HEAD's file is "
                         f'{head_sha[:12]}')
        notes.append('re-run `corner_gallery.py render`, reload the page and export again (or '
                     'pass --allow-blind-change if the change is deliberate)')
    return lost, notes


# ----------------------------------------------------------------------------- scoring

def outcome(corner_verdicts):
    """present / absent / undetermined from {corner: verdict}."""
    vs = list(corner_verdicts.values())
    if any(v == 'present' for v in vs):
        return 'present'
    if vs and all(v == 'absent' for v in vs):
        return 'absent'
    return 'undetermined'


def verdict_map(u, which='blind'):
    m = u.get(which) if which == 'blind' else u.get('corners')
    return {k: (e or {}).get('verdict') for k, e in (m or {}).items()}


def kind_map(u, which='blind'):
    """{corner: absent_kind}, from the read's own reasons only. In the blind read that is the
    reasons given before the reveal: a reason added after it is reported apart
    (after_kind_map), because the revealed inventory can bias it on exactly the NA question
    (an `NA` with no `RAMPTYPE` invites "no sidewalk here"; PR #141 review S3)."""
    m = u.get('blind') if which == 'blind' else u.get('corners')
    return {k: (e or {}).get('absent_kind') for k, e in (m or {}).items()}


def after_kind_map(u):
    """{corner: absent_kind} for the reasons added after the reveal to a corner rated absent
    both before and after it, with no reason in the blind read (kinds_from_after counts
    them)."""
    b, fin = u.get('blind') or {}, u.get('corners') or {}
    return {k: (fin.get(k) or {}).get('absent_kind') for k, e in b.items()
            if (e or {}).get('verdict') == 'absent' and not (e or {}).get('absent_kind')
            and (fin.get(k) or {}).get('verdict') == 'absent' and (fin.get(k) or {}).get('absent_kind')}


def kinds_from_after(u):
    return len(after_kind_map(u))


def classify_false_absence(item, verdicts):
    """One false-absence unit's class (FA_CLASSES); verdicts: {corner key: verdict}."""
    inv = [c for c in item['corners'] if c['inv_counts'].get('Available', 0) > 0]
    inv_keys = {str(c['corner']) for c in inv}
    if any(verdicts.get(k) == 'present' for k in inv_keys):
        return 'miss_at_inventory_corner'
    if any(v == 'present' for v in verdicts.values()):
        return 'miss_elsewhere'
    if any(verdicts.get(k) != 'absent' for k in inv_keys) or not inv_keys:
        return 'undetermined'
    late = True
    for c in inv:
        newest = max((v.get('capture_date') or '' for v in c['views']), default='')
        for p in c['inventory']:
            if p['class'] != 'Available':
                continue
            inst = (p.get('instdate') or '')[:7]
            if not (inst and newest and inst > newest):
                late = False
    return 'artifact_built_after_imagery' if late else 'artifact_inventory_or_geometry'


def fa_dating(item):
    """{corner key: {newest_shown, newest_available, instdates}} at the corners holding an
    `Available` point: the imagery the rater judged vs the newest the build had."""
    out = {}
    for c in item['corners']:
        if not c['inv_counts'].get('Available', 0):
            continue
        out[str(c['corner'])] = {
            'newest_shown': max((v.get('capture_date') or '' for v in c['views']), default='')
            or None,
            'newest_available': c.get('newest_available'),
            'instdates': sorted((p.get('instdate') or '')[:7] for p in c['inventory']
                                if p['class'] == 'Available')}
    return out


def scorable(u, which='blind'):
    """Whether a unit enters a read: the blind read takes every unit with blind verdicts
    (frozen at the first completion, so a reopened unit still has them); the final read
    takes complete units only."""
    u = u or {}
    return u.get('blind') is not None if which == 'blind' else bool(u.get('complete'))


def score_rater(items, verdicts, snapshot, which='blind', exclude=()):
    """The per-rater report (dict) from the blind (default) or final verdicts; see scorable
    for which units enter each read. exclude: units left out (the without-live-imagery read)."""
    units = verdicts.get('units') or {}
    exclude = set(exclude)
    done = {i['unit']: units[i['unit']] for i in items
            if scorable(units.get(i['unit']), which) and i['unit'] not in exclude}
    out = {'which': which, 'scored': len(done), 'units': len(items), 'excluded': sorted(exclude),
           'complete': sum(1 for i in items if (units.get(i['unit']) or {}).get('complete')),
           'reopened_with_blind': sum(1 for i in items if (units.get(i['unit']) or {}).get('blind')
                                      is not None and not units[i['unit']].get('complete')),
           'edited_after_inventory': sum(1 for u in done.values() if verdict_edited(u)),
           'kinds_after_inventory': sum(1 for u in done.values() if kinds_from_after(u)),
           'kinds_from_after_corners': sum(kinds_from_after(u) for u in done.values()),
           'parts': {}}
    rows = []
    for part in ('false_absence', 'na_noramp', 'clean'):
        its = [i for i in items if i['part'] == part]
        dn = [i for i in its if i['unit'] in done]
        oc = {o: 0 for o in OUTCOMES}
        corner = {v: 0 for v in VERDICTS}
        kinds = {k: 0 for k in ABSENT_KINDS + ('unspecified',)}
        after = {k: 0 for k in ABSENT_KINDS}
        for i in dn:
            vm, km = verdict_map(done[i['unit']], which), kind_map(done[i['unit']], which)
            am = after_kind_map(done[i['unit']]) if which == 'blind' else {}
            o = outcome(vm)
            oc[o] += 1
            rows.append({'unit': i['unit'], 'part': part, 'outcome': o})
            for c in i['corners']:
                k = str(c['corner'])
                if part == 'na_noramp' and not c['inv_counts'].get('NA_noramp'):
                    continue     # corner level for NA: only the corners holding the NA points
                v = vm.get(k)
                if v in corner:
                    corner[v] += 1
                if v == 'absent':
                    kinds[km.get(k) or 'unspecified'] += 1
                if am.get(k):
                    after[am[k]] += 1
        p = {'n': len(its), 'scored': len(dn), 'outcomes': oc,
             'unit_absent_share': share(oc['absent'], oc['absent'] + oc['present']),
             'unit_absent_conservative': share(oc['absent'], len(dn)),
             'corner_verdicts': corner,
             'corner_absent_share': share(corner['absent'], corner['absent'] + corner['present']),
             'absent_kinds': kinds, 'absent_kinds_added_after_reveal': after}
        if part == 'false_absence':
            cls = {c: 0 for c in FA_CLASSES}
            per, dating = {}, {}
            for i in dn:
                c = classify_false_absence(i, verdict_map(done[i['unit']], which))
                cls[c] += 1
                per[i['unit']] = c
                dating[i['unit']] = fa_dating(i)
            miss = cls['miss_at_inventory_corner'] + cls['miss_elsewhere']
            art = cls['artifact_built_after_imagery'] + cls['artifact_inventory_or_geometry']
            stale = sorted(u for u, d in dating.items() for e in d.values()
                           if (e['newest_available'] or '') > (e['newest_shown'] or ''))
            p.update({'classes': cls, 'per_unit': per, 'dating': dating,
                      'shown_older_than_available': stale,
                      'real_misses': miss, 'artifacts': art,
                      'real_miss_share': share(miss, miss + art)})
        out['parts'][part] = p
    out['rows'] = rows
    # stratified, descriptive: absence precision against the rater over the sampled strata
    pops = snapshot.get('populations') or {}
    strata = []
    for part, conf in (('clean', 'absent'), ('na_noramp', 'absent'),
                       ('false_absence', None)):
        p = out['parts'][part]
        if part == 'false_absence':
            k = p['artifacts']
            n = p['real_misses'] + p['artifacts']
        else:
            k, n = p['outcomes']['absent'], p['outcomes']['absent'] + p['outcomes']['present']
        strata.append((part, pops.get(part, 0), k, n))
    if all(n for _p, _N, _k, n in strata):
        tot = sum(N for _p, N, _k, _n in strata)
        est = sum(N * k / n for _p, N, k, n in strata) / tot
        # per-stratum variance from the Agresti-Coull adjusted share (k + 2) / (n + 4): a
        # stratum at k/n = 0 or 1 would otherwise contribute zero variance and the interval
        # would come from the other strata alone (review N2)
        var = sum((N / tot) ** 2 * ((k + 2) / (n + 4)) * (1 - (k + 2) / (n + 4)) / (n + 4)
                  * max(0.0, 1 - n / N) for _p, N, k, n in strata if N)
        out['stratified'] = {'estimate': round(est, 4),
                             'ci95': [round(max(0.0, est - 1.96 * math.sqrt(var)), 4),
                                      round(min(1.0, est + 1.96 * math.sqrt(var)), 4)],
                             'ci_method': 'conservative, ad hoc: normal interval around the '
                                          'unadjusted estimate, Agresti-Coull per-stratum '
                                          'variance, finite-population corrected, clipped to '
                                          '[0, 1]',
                             'covered_units': tot, 'absent_units': ABSENT_TOTAL,
                             'not_covered': ABSENT_TOTAL - tot}
    else:
        out['stratified'] = None
    return out


# --------------------------------------------------------------------------- agreement

def cohen_kappa(pairs, cats=VERDICTS):
    """Cohen's kappa over (a, b) category pairs; None when undefined.

    >>> cohen_kappa([('present', 'present'), ('absent', 'absent'), ('absent', 'present')])
    0.4
    """
    n = len(pairs)
    if not n:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    pe = sum((sum(1 for a, _ in pairs if a == c) / n) * (sum(1 for _, b in pairs if b == c) / n)
             for c in cats)
    if pe >= 1:
        return None
    return round((po - pe) / (1 - pe), 4)


def agreement(items, va, vb):
    ua, ub = va.get('units') or {}, vb.get('units') or {}
    both = [i for i in items if scorable(ua.get(i['unit'])) and scorable(ub.get(i['unit']))]
    pairs, unit_pairs = [], []
    for i in both:
        a, b = verdict_map(ua[i['unit']]), verdict_map(ub[i['unit']])
        for c in i['corners']:
            k = str(c['corner'])
            pairs.append((a.get(k), b.get(k)))
        unit_pairs.append((outcome(a), outcome(b)))
    return {'units_both_blind': len(both), 'corners': len(pairs),
            'corner_agree': share(sum(1 for a, b in pairs if a == b), len(pairs)),
            'corner_kappa': cohen_kappa(pairs),
            'unit_outcome_agree': share(sum(1 for a, b in unit_pairs if a == b), len(unit_pairs)),
            'unit_outcome_kappa': cohen_kappa(unit_pairs, OUTCOMES)}


# ------------------------------------------------------------------------------ report

def render_report(snapshot, items, results, problems, agree=None):
    lines = ['# Corner present/absent gallery (RampNet#243): scores', '',
             f"Items sha256 `{snapshot['items_sha256']}`, seed {snapshot['seed']}. Scored on the "
             'blind verdicts (given before the city inventory was shown), every unit that has '
             'them; the final verdicts, complete units only, are the sensitivity read. Definitions: the docstring of '
             '`scripts/corner_gallery_score.py`.', '']
    if not results:
        lines.append('No verdicts file yet: nothing has been rated.')
    for rater, res in results.items():
        b, f = res['blind'], res['final']
        lines += [f'## Rater `{rater}`', '']
        if problems.get(rater):
            lines += [f'**INVALID ({len(problems[rater])} problems); not scored.**', '']
            lines += [f'- {p}' for p in problems[rater][:30]] + ['']
            continue
        if b['scored'] < b['units']:
            lines += [f"**INTERIM: {b['scored']} of {b['units']} units rated.** Every share below "
                      f"is over the rated units only.", '']
        lines += [f"{b['complete']} of {b['units']} units complete; {b['scored']} with blind "
                  f"verdicts ({b['reopened_with_blind']} reopened and not completed again); "
                  f"{b['edited_after_inventory']} with a verdict changed after the inventory was "
                  f"shown; {b['kinds_after_inventory']} with absence reasons added after it "
                  f"({b['kinds_from_after_corners']} corners; reported on their own row, never in "
                  f"the blind kinds of absence or in present/absent).", '']
        na, fa, cl = b['parts']['na_noramp'], b['parts']['false_absence'], b['parts']['clean']
        lines += ['### `NA` with no `RAMPTYPE`: does the city mean "no ramp"?', '',
                  f"- Units rated absent at every corner, of units decided: "
                  f"**{fmt(na['unit_absent_share'])}** (blind); final "
                  f"{fmt(f['parts']['na_noramp']['unit_absent_share'])}.",
                  f"- Outcomes: {na['outcomes']} of {na['scored']} scored "
                  f"(population {snapshot['populations']['na_noramp']}, sample {na['n']}). "
                  f"Conservative (undetermined counted against): "
                  f"{fmt(na['unit_absent_conservative'])}.",
                  f"- Corners holding the `NA` points: {na['corner_verdicts']}; absent share "
                  f"{fmt(na['corner_absent_share'])}; kinds of absence (blind reasons only) "
                  f"{na['absent_kinds']}.",
                  f"- Reasons added after the reveal at those corners (absent before and after, "
                  f"no blind reason; can be biased by the inventory): "
                  f"{na['absent_kinds_added_after_reveal']}.", '',
                  f"### The {fa['n']} false absences ({fa['scored']} of {fa['n']} scored)", '',
                  f"- Classes: {fa.get('classes')}.",
                  f"- Real misses {fa.get('real_misses')}, artifacts {fa.get('artifacts')}; "
                  f"real-miss share of decided: **{fmt(fa['real_miss_share'])}** (blind); final "
                  f"{fmt(f['parts']['false_absence']['real_miss_share'])}.",
                  f"- Units where an inventory corner's newest crop shown is older than the "
                  f"newest pano available to the build: "
                  f"{len(fa.get('shown_older_than_available') or [])} (expected 0; per-corner "
                  f"dates are under `dating` in score.json).", '',
                  '### Control: clean absences', '',
                  f"- Rated absent at every corner, of decided: **{fmt(cl['unit_absent_share'])}**"
                  f"; outcomes {cl['outcomes']}; corner level {fmt(cl['corner_absent_share'])}.",
                  '']
        live, wl = res.get('used_live_imagery') or [], res.get('blind_without_live')
        lines += ['### Units rated with live imagery', '']
        if not live:
            lines += ['None recorded (the page flag `used_live_imagery`, or the hand-recorded '
                      f"`{live_sidecar_name(rater)}`).", '']
        else:
            wna, wfa, wcl = (wl['parts'][p] for p in ('na_noramp', 'false_absence', 'clean'))
            lines += [f"{len(live)} unit(s): " + ', '.join(f'`{u}`' for u in live) + '. Live '
                      'imagery (a look-around link to Google Street View or Project Sidewalk '
                      'Explore) is neither pinned by `images.sha256` nor dated like the crops, and '
                      'the false-absence dating compares the install date with the crops only. '
                      'The blind read without these units:', '',
                      f"- `NA` units rated absent at every corner, of decided: "
                      f"{fmt(wna['unit_absent_share'])} (with them {fmt(na['unit_absent_share'])}).",
                      f"- False absences: classes {wfa.get('classes')}; real-miss share "
                      f"{fmt(wfa['real_miss_share'])} (with them {fmt(fa['real_miss_share'])}).",
                      f"- Control: {fmt(wcl['unit_absent_share'])} (with them "
                      f"{fmt(cl['unit_absent_share'])}).", '']
        st = b.get('stratified')
        if st:
            lines += ['### Stratified estimate (descriptive, not the decision rule)', '',
                      f"Absence precision against the rater over the sampled strata "
                      f"({st['covered_units']} of {st['absent_units']} absent units; the other "
                      f"{st['not_covered']} are the 9 non-target false absences and 2 'other' "
                      f"units): {st['estimate']:.3f}, 95% "
                      f"[{st['ci95'][0]:.3f}, {st['ci95'][1]:.3f}] (conservative, ad hoc: Agresti-Coull "
                      f"per-stratum variance, normal interval, clipped to [0, 1]).", '']
        lines += ['### Per unit', '',
                  '| unit | part | outcome (blind) | false-absence class | live imagery |',
                  '|---|---|---|---|---|']
        for r in b['rows']:
            lines.append(f"| `{r['unit']}` | {r['part']} | {r['outcome']} | "
                         f"{fa.get('per_unit', {}).get(r['unit'], '')} | "
                         f"{'yes' if r['unit'] in live else ''} |")
        lines.append('')
    if agree:
        lines += [f"## Agreement `{agree['a']}` vs `{agree['b']}`", '',
                  f"{agree['units_both_blind']} units with blind verdicts from both, {agree['corners']} "
                  f"corners. Corner agreement {fmt(agree['corner_agree'])}, kappa "
                  f"{agree['corner_kappa']}. Unit outcome agreement "
                  f"{fmt(agree['unit_outcome_agree'])}, kappa {agree['unit_outcome_kappa']}.", '']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bundle', type=Path)
    ap.add_argument('--a', default=None, help='rater A for agreement')
    ap.add_argument('--b', default=None, help='rater B for agreement')
    ap.add_argument('--out', type=Path, default=None, help='default <bundle>/score')
    ap.add_argument('--allow-blind-change', action='store_true',
                    help='score even though a blind read frozen in HEAD is missing or changed '
                         'in the working verdicts file (review SF1); default: refuse')
    args = ap.parse_args(argv)
    snapshot, items, files = load_bundle(args.bundle)
    items_sha = sha256_file(Path(args.bundle) / 'items.jsonl')
    if items_sha != snapshot['items_sha256']:
        raise SystemExit('items.jsonl does not match snapshot.json')
    refused = False
    for rater, v in files.items():
        path = Path(args.bundle) / f'verdicts__{rater}.json'
        lost, notes = check_against_head(path, v)
        if lost:
            verb = 'ALLOWED (--allow-blind-change)' if args.allow_blind_change else 'REFUSED'
            print(f'{path.name}: {verb}: {len(lost)} blind read(s) frozen in HEAD are missing or '
                  f'changed:', file=sys.stderr)
            for x in lost:
                print('  ' + x, file=sys.stderr)
            refused = refused or not args.allow_blind_change
        for n in notes:
            print(('  ' if lost else 'note: ') + n, file=sys.stderr)
    if refused:
        return 2
    import corner_gallery as cg          # the tag-set registry; stops on an edited snapshot set
    tv, tags = cg.tag_set_for(snapshot)
    problems, results = {}, {}
    for rater, v in files.items():
        problems[rater] = validate(v, items, items_sha, snapshot.get('rubric'),
                                   snapshot.get('rubric_version', 1), tags, tv)
        if v.get('rater') != rater:
            problems[rater].append(f"file name says rater {rater!r}, the file {v.get('rater')!r}")
        side = load_live_sidecar(args.bundle, rater)
        if side is not None:
            problems[rater] += validate_live_sidecar(side, v, items_sha)
        live = live_units(v, side)
        results[rater] = {'blind': score_rater(items, v, snapshot, 'blind'),
                          'final': score_rater(items, v, snapshot, 'final'),
                          'used_live_imagery': live,
                          'blind_without_live': score_rater(items, v, snapshot, 'blind', live)}
        print(f"verdicts__{rater}.json: "
              f"{'valid' if not problems[rater] else f'{len(problems[rater])} problem(s)'}; "
              f"{results[rater]['blind']['complete']} complete units, "
              f"{results[rater]['blind']['scored']} with blind verdicts")
        for p in problems[rater][:10]:
            print('  ' + p)
    if snapshot.get('mode') == 'sample':
        # A sample bundle (#169, `corner_gallery.py build --items-from`) rates a rule's own
        # sample, not gallery 243's three parts, so this report's populations do not exist.
        # Validation above still applies; the score is corner_labels.py's.
        print(f"{Path(args.bundle).name} is a sample bundle (snapshot mode 'sample'): verdicts "
              f"validated above, nothing scored here. Score it with:\n  "
              f"{snapshot.get('scorer') or 'scripts/corner_labels.py score --sample ... --bundle ...'}",
              file=sys.stderr)
        return 1 if any(problems.values()) else 0
    agree = None
    if args.a and args.b:
        for r in (args.a, args.b):
            if r not in files:
                raise SystemExit(f'no verdicts__{r}.json in {args.bundle}')
        agree = dict(agreement(items, files[args.a], files[args.b]), a=args.a, b=args.b)
    out = args.out or Path(args.bundle) / 'score'
    out.mkdir(parents=True, exist_ok=True)
    report = render_report(snapshot, items, results, problems, agree)
    with open(out / 'report.md', 'w', encoding='utf-8', newline='\n') as f:
        f.write(report)
    with open(out / 'score.json', 'w', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps({'items_sha256': items_sha, 'problems': problems,
                            'results': results, 'agreement': agree}, indent=1,
                           sort_keys=True) + '\n')
    print(report)
    return 1 if any(problems.values()) else 0


if __name__ == '__main__':
    sys.exit(main())
