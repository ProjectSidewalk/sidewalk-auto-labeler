# SPEC-242b: shared review-sheet module, card-page parity (ProjectSidewalk/sidewalk-auto-labeler#242)

Approved by Jon 2026-12-15 (plan in PLAN-242.md + REVIEW-242.md beside this file; this spec supersedes
them where they differ). Implement in the worktree
`C:\Users\jonf\AppData\Local\Temp\claude\s\688959461030\scratchpad\wt-242b`
(branch `242-review-sheet-card-parity`, based on `origin/220-ns-review-sheet-impl` at 5572d47, which is
PR #236's head). Do NOT touch `D:\Git\sidewalk-auto-labeler` itself, and do not push or open a PR — the
parent session reviews and pushes.

## Scope rule (Jon)

The module is for **card-based** GT pages: one verdict per card (crosswalks, curb ramps, NoSidewalk).
Bespoke GT tools (panos, AR overlays, bounding boxes) are out of scope; don't mention or constrain them.

## Files

`scripts/review_sheet.py`, `scripts/review_sheet.js`, `scripts/review_sheet_page.html`, new tests in
`tests/test_review_sheet_parity.py` (append there; do NOT append to `tests/test_review_sheet.py`
— another branch carries its own copy and must merge without conflicts. Editing existing lines
in test_review_sheet.py only where an existing test must change is OK but keep it minimal),
`docs/commands.md` (the "Review sheets" section), `CLAUDE.md` (only the existing `review_sheet.py`
row if any; keep the change < 300 chars; `tests/test_claude_md_size.py` enforces 50,000 chars),
and the two callers `scripts/ns_stretch_review.py`, `scripts/tilt_review_sheet.py`.

Conventions: vanilla JS, JSDoc on every new function, pure `rs*` functions with node tests (see
`run_node` / `FAKE_STORAGE` in tests/test_review_sheet.py; import them from there), DOM glue inside
`rsMount`, a11y by default (every key has a button, aria-pressed, focus management, `announce()`),
2-space indent. Lean tests: pin behaviour Jon relies on; no new test infrastructure. Run tests with
`C:\Users\jonf\anaconda3\envs\sidewalk-auto-labeler\python.exe -m pytest tests/test_review_sheet.py
tests/test_review_sheet_parity.py -q` (pytest -q prints no summary on success; branch on the exit code),
and the full suite once at the end (it takes >2 min; run it in the background).
Commit in logical steps with clear messages ending with:

    Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    Claude-Session: https://claude.ai/code/session_01HFUXRX1Y9ZuhdZGsU7k6nR

Use `git commit -F <file>` (write the message to a file in the scratchpad first).

## Hard constraint: never lose or re-key saved verdicts

`items_sha` and `rsStateKey` / `rsUndoKey` are pinned by `tests/test_review_sheet_parity.py`; do not
change them. The state blob rule "later versions may only add fields" holds. Every new state field is
optional and absent on old blobs.

## Features

### 1. Export file name carries the task and a timestamp (Jon: "verdicts_jonf is not good enough")

- The downloaded name becomes `<sheet>[__<label>]__<YYYY-MM-DD_HHMM>.json`, local time at export, built
  by a pure `rsExportName(sheet, label, date)`. Characters outside `[A-Za-z0-9._-]` in sheet/label
  become `_`.
- `build_card_sheet` gains optional `export_label=None` (e.g. the rater). `export_name` becomes
  optional and deprecated: if given, its stem (minus `.json`) is used as the label, so old callers keep
  working (another branch, 220-teacher-spotcheck, calls it with `export_name=f'verdicts__{rater}.json'`
  and must not break on merge).
- Update `ns_stretch_review.py` and `tilt_review_sheet.py` to pass `export_label` (rater / nothing).
  Their score/read step: `--verdicts PATH` still wins; the default becomes the newest
  `<bundle>/<sheet>__<label>__*.json` (names sort by timestamp), falling back to the old fixed name if
  none exists; refuse with a clear message if nothing is found. Update their docstrings and the
  commands.md text that names the old file.
- The orphan download (`<sheet>_earlier_work.json`) gets the same timestamp treatment.

### 2. `rated_at`

`rsCommit` stamps the action with `at: now` for rate/clear; `rsApply` stores `rated_at` on the card.
Undo records and restores it exactly. Export includes it per card only when present (the pinned
seven-key export shape in test_review_sheet.py must still pass).

### 3. Carry verdicts over across rebuilds (same task only)

Crosswalk pages are rebuilt mid-round with added cards and keep Jon's verdicts today because their key is
the label alone. The module keys on the item list, so a rebuild orphans the state.

- Store a `bind_sha` (sha256 of the bind string, first 16 hex; `null` when no bind) in the config and in
  the saved state blob (new optional field, written on every save).
- On boot, when the current key is ABSENT (never when present), and `carry_over` is on (new
  `build_card_sheet(carry_over=True)` default): read same-sheet orphan states (reuse `rsOrphans`'s scan;
  skip backups and undo keys) whose stored `bind_sha` equals this page's. Old blobs with no `bind_sha`
  are NOT carried (another bind deliberately starts empty: rater, rubric, images). Pure
  `rsCarryOver(orphanStates, cardIds)` merges per card: only cards on this page, newest `rated_at` (else
  the later orphan) wins, a decided card beats an undecided one. Mark carried cards `carried: true`
  (cleared when the rater changes that card; undo restores the flag exactly). Write the new key once.
  Never modify or delete the orphan keys. Banner: "Carried over N verdicts from an earlier version of
  this page." via the existing status/announce path, plus the existing orphans notice as today.
- Legacy crosswalk import: `build_card_sheet(legacy_import={'key': 'cw274-rate-<label>', 'shape':
  'cw274_v1'})`. Same moment (current key absent), pure `rsLegacyState(raw, shape)` converts
  `{card_id: {verdict, note, rated_at}}`: empty verdict -> null; `rated_at: "prefill"` -> card gets
  `carried: true` and no `rated_at`; unknown/unparseable -> nothing. Read-only on the legacy key.
  Verdict values pass through `verdict_aliases` as usual. Legacy undo stack is not imported.
  Precedence when both exist: same-bind orphans first, then legacy fills cards still undecided.
- Tests: exact conversion; carry only same bind; no carry when the current key exists; orphan/legacy
  bytes unchanged; carried flag survives undo; cards not on the page dropped.

### 4. Hide decided remembered across reloads

Persist the checkbox in localStorage under `reviewsheet-ui:<sheet>` (outside the `reviewsheet:` state
prefix so rsOrphans never sees it; add a test). Default stays off for a sheet never seen.

### 5. Large (zoom) view behaves like the crosswalk pages Jon uses

- **Click a verdict in the zoom view: rate, then move to the next card** (Jon approved). Next = the next
  undecided visible card after this one in page order (`rsNextUndecided`); at the end, stay and
  announce "Last card". A click that CLEARS (re-click toggle) does not move. Digits in the zoom view
  already advance; keep them consistent with this.
- **Arrow keys step cards** (ArrowLeft/ArrowRight) while the zoom view is open and look-around is not
  active (check `rsIsLookKey`/look state so the pano viewer keeps its arrows). Pure
  `rsStepCard(order, hidden, id, step)` over visible cards; hold at the ends with an announcement.
  Add "Previous card" / "Next card" buttons in the zoom bar with `aria-keyshortcuts`.
- **Sharper image + marks-free variant:** optional per-card (and per-view) `zoom_img` and
  `zoom_img_clean`. Zoom shows `zoom_img` when given, else the card image. `m` (and a button) toggles to
  the clean image when `zoom_img_clean` exists; pure `rsZoomSrc(shown, marksOn)`. Keep the existing SVG
  marks toggle working for cards that have marks.
- **`n` key** = Next undecided (same as the button) outside text fields.

### 6. Caption on single-image cards

Optional card `caption`, rendered under the image, linked by `aria-describedby`; shown in the zoom view
too.

### 7. Data-URI de-dup

When a card's `img` starts with `data:`, leave it out of the JSON config and read the `<img>` element's
`src` from the DOM, so single-file crosswalk pages don't carry every image twice.

### 8. `vendor` command

`python scripts/review_sheet.py vendor DEST` copies `review_sheet.py`, `review_sheet.js`,
`review_sheet_page.html` and `vendor/PanoImageAdjustments.js` into DEST (same relative layout the module
needs to run) and writes `DEST/REVIEW_SHEET_VENDOR.json`: source repo, `git rev-parse HEAD`, whether the
four files are clean in git, and sha256 per file. No raising self-check at build time. Document in
commands.md the consumer-side check (a test in the consumer repo that re-hashes the files against the
manifest) and the `.gitattributes` line `<dir>/** text eol=lf`. One test: vendor into tmp, manifest
hashes match.

### 9. Docs

- commands.md "Review sheets": the features above (keys table: digits, 0, n, Enter, Esc, m, arrows,
  [, ], l, Ctrl+Z), export naming, carry-over rules and when a page starts empty, `legacy_import`,
  `vendor`, and an archiving recipe for GT efforts (copy the page bundle + Jon's exports to the
  archive folder, `sha256sum` manifest; Jon's standing rule: archive what cannot be rebuilt). Keep it
  tight.
- Module JSDoc header: list the new storage keys (`reviewsheet-ui:`), the state fields (`rated_at`,
  `carried`, `bind_sha`), and the config fields.

## Not in scope

No `archive`/`demo`/`check` commands, no version integers, no RampNet changes, no changes to
`220-teacher-spotcheck`, no PR, no push.

## Report back

Commits (sha + subject), test results (exit codes), anything you could not do or decided differently
and why, and any behaviour you could not test without a browser. Be concise.
