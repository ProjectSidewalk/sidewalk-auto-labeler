# PLAN-242: one review-sheet module for every GT rating page

Written by Fable 5.2 (planner subagent), 2026-12-15, for ProjectSidewalk/sidewalk-auto-labeler#242.
Saved verbatim by the parent session (the planner ran read-only).

## Corrections to the brief and the issue

1. **RampNet `crosswalk-s8`:** d42f9d7c is the local head in `D:\Git\RampNet-wt\crosswalk-s8`, one commit ahead of origin (3be81646). It is unpushed. The scratch `s8tools/score_274.py` is the same as d42f9d7c apart from line endings. A newer copy may exist on klone; not visible.
2. **Aliases:** `rsParse`/`rsBootstrap` aliases map verdict values only. A legacy blob is read as a state with zero cards, silently, and the key differs anyway.
3. **Storage binding:** the module binds state to the item list (`reviewsheet:<sheet>:<items_sha>`); the crosswalk page binds to the label only. Rebuilding a crosswalk page with added cards keeps verdicts today and would not on the module.
4. **Branch bases:**
   - `220-teacher-spotcheck` sits on `220-phase1-teacher` (PR #240, then #231, #230, main), 4 commits ahead.
   - Its four module files equal #236's plus 6d4d2c8 exactly; commit 0a06784 copied them wholesale.
   - #236's base is `220-side-intervals-eval`, not main. It is mergeable and its pytest check passes.
5. **The two stacks conflict:** a trial `git merge-tree` shows conflicts in the four module files, `CLAUDE.md` and `docs/commands.md`.
6. **More than four builders:** about 20 Python files on RampNet main build localStorage pages, and scratch has at least six more. The rule can only cover new pages.
7. **The main clone has the old module:** `D:\Git\sidewalk-auto-labeler` is on `add-rio-linda-area`. `build_page_v2.py` does `sys.path.insert(0, 'D:/Git/sidewalk-auto-labeler')`, so a path import there picks up the old copy.
8. **Blind crosswalk pages are blind in captions only:** conf, city, mode and year sit in each card's `data-meta`.

## 1. Parity table: crosswalk page versus module

"Module" means `origin/220-teacher-spotcheck` (#236 plus 6d4d2c8).

| Crosswalk page (`score_274.py` + `add_undo.py`) | Module today | Action |
|---|---|---|
| Click hides at once under "hide rated" | `rsClickHides`, then `advance` | Upstream 6d4d2c8 (PR A) |
| Undo button, Ctrl+Z, stack of 500 in localStorage | `rsUndo*`, `{type:'restore'}` | Upstream 6d4d2c8 (PR A) |
| Re-click clears | `rsResolve` toggle | Already there; pinned by test |
| Pressing the same digit again clears | A digit never toggles; `0` clears | Keep the module's; tell Jon |
| Digit rates, then focuses the next visible card | Digit rates, then next undecided | Keep the module's |
| `n` goes to the first unrated card | Button only | Add `n` key (PR B2) |
| Large view shows a wider, sharper image | Zoom shows the card image | Add `zoom_img` (PR B2) |
| M swaps to a marks-free image | `m` toggles SVG overlay marks only | Add `zoom_img_clean` (PR B2) |
| Arrows step cards in the large view | No card stepping | Add `rsStepCard` and two buttons (PR B2) |
| Click in the large view rates and steps on | Click rates and stays; digit advances | Keep the module's; tell Jon |
| Caption under each image | Only cards with `views` have captions | Add card `caption` (PR B2) |
| `prefill` seeds unrated cards | None | Add `prefill=` (PR B1) |
| `rated_at` per verdict | None | Add (PR B1) |
| Per-kind verdict sets and counts on one page (`gallery`) | One verdict list per sheet | Decision 4 |
| Export CSV, 13 columns, `ratings_{label}.csv` | Export JSON | Decision 5 |
| Rules box, worked examples, legend | `intro_html`, `reference_html` | No module change; content stays in `score_274.py` |
| Everything in one HTML as data URIs | Works, but `img` appears twice | De-duplicate (PR B2) |
| Key `cw274-rate-{label}`, flat state | `reviewsheet:<sheet>:<items_sha>` | Importer (PR B1) |
| Undo flashes the restored card | Focuses and announces it | Keep the module's |

## 2. Branches and PR order

Merge style is `gh pr merge --merge` throughout.

**Start point.** Branch `242-review-sheet-parity` from `origin/220-ns-review-sheet-impl` (d77dad2). Do not branch from the spot-check branch; that would drag in 34 unrelated commits from the #230/#231/#240 stack.

**Before starting,** run `git log 6d4d2c8..origin/220-teacher-spotcheck -- scripts/review_sheet.* tests/test_review_sheet.py`. Today it is empty. If the in-flight spot-check fix adds module commits, cherry-pick those too.

**Spot-check branch.** Nobody touches it. Its built page has the JS inlined, so module changes elsewhere cannot reach it. When that stack later merges main:
- Resolve the four module files by taking main's: `git checkout origin/main -- scripts/review_sheet.py scripts/review_sheet.js scripts/review_sheet_page.html tests/test_review_sheet.py`.
- Resolve `CLAUDE.md` and `docs/commands.md` by hand.
- Do not re-run `ns_teacher_spotcheck.py build` until Jon has exported and `score` has run. A rebuild keeps the key, because `bind_for` leaves out `tool_commit`. But `score` compares the export's `meta` to `build.json`, and a rebuild changes `tool_commit`.

**PRs in sidewalk-auto-labeler** (all can be written now):

| PR | Branch | Base | Content | Waits on |
|---|---|---|---|---|
| A | `242-review-sheet-parity` | `220-ns-review-sheet-impl` | Cherry-pick 6d4d2c8, wiring test, version stamp, hash pins | #233, #234, #236 merged |
| B1 | `242-rs-state` | A | `rated_at`, `prefill`, legacy importer | A |
| B2 | `242-rs-zoom` | B1 | `zoom_img`, clean variant, card step, `n`, caption, data-URI de-dup | B1 |
| C | `242-rs-archive` | B2 | Export additions, `archive` command | B2 |
| D | `242-rs-vendor` | C | `vendor` and `check` commands, docs, `CLAUDE.md` row | C |

Open B1 to D as PRs only when their base has landed, so the open stack stays shallow.

**Later:**
- **E (RampNet):** vendor the module and port `score_274.py`. Waits on A to D on main, on d42f9d7c being pushed, and on a crosswalk round boundary.
- **F (dotfiles):** the global rule. Waits on A merged and Jon's approval of the text.

## 3. PR A: upstream parity and pin it

1. `git cherry-pick -x 6d4d2c8`. Clean, because the four files equal that commit's parent.
2. Add `RS_VERSION` (integer) to `review_sheet.js` and `MODULE_VERSION` to `review_sheet.py`. A test asserts they agree. The page footer shows "review sheet vN · <js sha8>".
3. Parity test in `tests/test_review_sheet.py`, in two layers:
   - **Behaviour:** `test_click_hide_undo_and_reclick_clear` already runs the pure functions under node. It fails if `rsClickHides`, the `rsUndo*` functions, the Ctrl+Z branch of `rsKeyAction` or the `rsResolve` toggle is removed or changes.
   - **Wiring:** new `test_parity_features_are_wired`. It builds a page with `build_card_sheet`, takes the inlined `rsMount` body, and asserts:
     - the grid verdict handler calls `rate(id, b.dataset.verdict, true)` and then `rsClickHides(state, id, hideOn)`;
     - the zoom handler does the same with `zoomId`;
     - `rate` calls `recordUndo`, which calls `rsUndoPush`;
     - `$('rs-undo')` has a click listener on `doUndo`, and `a.type === 'undo'` calls `doUndo()`;
     - `doUndo` uses `rsUndoPop` and `rsUndoAction`;
     - the page has exactly one `id="rs-undo"` and one `id="rs-hide"`.
   - **Limit:** the wiring layer is a text check. No DOM stub and no browser harness, by the test file's own rule. It catches removal and unwiring; it cannot catch a handler that is wired but wrong at runtime.
4. Pin the keys: literal expected values for `items_sha(['a','b'])`, for `items_sha(['a','b'], bind='x')`, and for `rsStateKey`. Ask the spot-check session to pin `4f211a1ce8d053e8` in its own test.
5. Optional: `python scripts/review_sheet.py demo --out DIR` writes a six-card synthetic page with no imagery, for a hand check. The implementer runs it in a browser and records that in the PR.

## 4. PR B1: state additions and the legacy importer

All additive. The state rule "later versions may only add fields" holds.

- **`rated_at`:** `rsCommit` stamps `at: now` on resolved rate and clear actions. `rsApply` stores it as `rated_at`. `rsUndoPush` records it and restore puts it back. The export carries it only when present, so the pinned seven-key export test still passes.
- **`prefill={id: {verdict, note}}`:**
  - Python checks the ids and verdict values.
  - Applied as an overlay inside `rsParse(raw, aliases, prefill)`, the same way aliases are. Not a one-time write at boot, because `rsUpdate` replays onto the stored state and an in-memory prefill would be dropped.
  - Applies only to a card with no stored entry (the legacy rule).
  - Sets `prefilled: true`, removed when the rater rates, clears or restores. The state text says "carried over".
- **Legacy importer:** `build_card_sheet(legacy_import={'key': 'cw274-rate-<label>', 'shape': 'flat_v1'})`.
  - Pure `rsLegacyState(raw, shape)` converts `{id: {verdict, note, rated_at}}`. An empty verdict becomes null. `rated_at: "prefill"` becomes `prefilled`. Adds `imported_from`.
  - `rsBootstrap` uses it only when the new key is absent. Writes the new key once.
  - Never writes or removes the legacy key, so the old page keeps working.
  - A banner says how many verdicts came across.
  - The legacy undo stack is not imported.
- **Tests:** exact conversion for rated, cleared and prefilled entries; a second boot ignores the legacy key; legacy bytes unchanged; an unreadable legacy value gives an empty state; `rsParse` on a legacy blob yields zero decided cards (records why aliases cannot do this).
- **Caveat:** the importer only works if the new page opens in the same browser and sees the same localStorage. Chrome is believed to share storage across `file://` pages and Firefox may not; unverified. So the dependable procedure is: Jon exports from the old page, the export is archived, and the new page is built with `--prefill`. The importer is a second safeguard.

## 5. PR B2: large view, keys, caption

- **`zoom_img` and `zoom_img_clean`** per card or view. Pure `rsZoomSrc(shown, marksOn)` picks the image. `cfg.marks` turns on when any clean variant exists. For baked-in marks only the zoom view's "Show marks" box is shown.
- **Card stepping:** pure `rsStepCard(order, hidden, id, step)` over visible cards, held at the ends with an announcement. `rsKeyAction` returns `{type:'card', step}` for left/right arrows, only while the zoom view is open and no look-around is active. Add "Previous card" and "Next card" buttons.
- **`n` key:** `{type:'next'}`, same as the Next undecided button.
- **`caption`** on single-image cards, linked with `aria-describedby`. `rsZoomLayout`'s caption rule becomes `!!z.caption`.
- **Data URIs:** when `img` starts with `data:`, leave it out of the config and read `img-<id>.src` from the DOM.
- **Tests:** pure-function cases for each, plus rendered-page assertions for the new ids.

## 6. PR C: exports and archiving

- **Export additions**, all optional and after the pinned keys: `module: {version, js_sha256_16}`; `build: {id}` (hash of config plus module); `counts: {cards, decided, prefilled}`; per-card `rated_at` and `prefilled`; `imported_from`.
- The export file name stays as it is; scorers read it by name.
- **`python scripts/review_sheet.py archive --bundle DIR --export FILE... --out DIR`:** reads each page's config from the bundle; refuses an export whose sheet, items hash or build id matches no page; copies exports to `<bundle>/exports/<exported_at>__<name>` without overwriting; writes `MANIFEST.sha256` over every file; makes `<sheet>__<items_sha>__<date>.tar` and prints its sha256. No upload; the makelab2 copy stays a separate step Jon gates.
- **Tests:** one, on a temporary bundle.

## 7. PR D: vendoring

**Recommendation: a copied directory with a manifest and a self-check.**

- No `pyproject.toml`, so an installable path means new packaging plus package data for the JS and HTML.
- Pages are built on klone and in scratch folders, where a pip install from git is one more thing to break.
- A copy makes each archived effort self-contained, which replication wants.
- A path import into a local clone is ruled out by correction 7.

**Commands:**
- `python scripts/review_sheet.py vendor DEST` copies `review_sheet.py`, `review_sheet.js`, `review_sheet_page.html`, `vendor/PanoImageAdjustments.js` and writes `REVIEW_SHEET_VENDOR.json` (source commit, module version, sha256 per file). Refuses when those files are dirty or the commit is not on `origin/main`.
- `python DEST/review_sheet.py check [--against SAL_CLONE]` verifies the copy against its manifest; with `--against`, reports whether it is behind `origin/main`.
- `build_card_sheet` in a vendored copy runs the self-check and raises on a local edit.

**Line endings:** the consumer repo needs `text eol=lf` on the vendored directory in `.gitattributes`.

**Docs:** extend "Review sheets" in `docs/commands.md` with vendoring, archiving, the hand-check list and a "GT page conventions" list for annotation tools. Edit only the existing `CLAUDE.md` row for `review_sheet.py` (file ~33,300 of 50,000 chars; keep the change under 300).

## 8. PR E: RampNet port

**Preconditions:** A to D on sidewalk-auto-labeler main; d42f9d7c pushed; the crosswalk session confirms no page is open mid-round.

**Rules:** no existing page is rebuilt; the first module-built page is for a new label; Jon tries it for a few minutes before a real round.

**Changes:**
- Vendor into `scripts/vendor/sal_review_sheet/`; add the `.gitattributes` line and `tests/test_review_sheet_vendored.py`.
- In `score_274.py`: `card_figure` returns a card dict; `rating_page` is removed; `cmd_cards` calls `build_card_sheet` with sheet `cw274-rate-<label>` (slugged), `prefill` and `legacy_import`; `DET_RULES`, `examples_html` and the legend stay, passed as `intro_html` / `reference_html`.
- Keep single-file data-URI pages.
- The builder writes a private `cards_<label>.csv` (card id plus metadata). Nothing unblinding goes on the page (fixes correction 8).
- New `score_274.py ratings-csv --export ... --cards ... --out ratings_<label>.csv` writes the legacy 13 columns; a test pins column order and one row.
- `cmd_gallery` follows decision 4.

**Retiring:** `add_undo.py` and `build_page_v2.py` stay where they are (archived experiments; `ARCHIVE_README.md` names `add_undo.py`). "Retire" means stop using them, not delete them.

## 9. What could break

- A page Jon is rating: nothing here rebuilds one; hash pins guard the key.
- Rebuilding with added cards: on the module this changes the items hash and orphans the state. Procedure: export, then rebuild with prefill.
- The pinned export shape: new fields appear only when set.
- Stack depth: eight PRs deep if all opened at once; open them as bases land.
- Later merge of the spot-check stack: conflicts certain; resolution in section 2.
- localStorage on `file://`: shared quota in some browsers; the importer's reach is uncertain.
- A stale klone copy of `score_274.py` would overwrite the port. Confirm with the crosswalk session.

## 10. Decisions for Jon

1. **Merge #233, #234 and #236 first?** Recommend yes.
2. **`build_page_v2.py` and other annotation tools.** Recommend exempting them from the module, holding them to a written conventions list, revisiting a shared core when a second annotation tool appears. Separately, get `build_page_v2.py` into git.
3. **Storage binding for crosswalk pages.** Recommend keeping the module's items-hash key and using export plus prefill to carry verdicts.
4. **`gallery` pages with per-kind verdict sets.** Recommend porting `cards` first and building `gallery` as one sheet per kind.
5. **Export format.** Recommend JSON as the single export, with a converter to the legacy CSV.
6. **Behaviour differences to accept** (module's in each case): a repeated digit does not clear; a click in the zoom view does not advance; arrows hold at the ends instead of closing.
7. **Prefilled cards count as decided and hide.** Recommend yes, with "carried over" shown.
8. **Vendoring by copy with a manifest.** Recommend yes.
9. **Single-file crosswalk pages with data URIs.** Recommend keeping them.
10. **The `demo` command.** Recommend adding it.
11. **Global rule text.** Recommend:

    > **GT rating pages:** every new page where Jon gives one verdict per card is built with the shared review-sheet module (`scripts/review_sheet.{py,js}` and `review_sheet_page.html`, canonical in ProjectSidewalk/sidewalk-auto-labeler; other repos use a copy made by `review_sheet.py vendor` and verified by `review_sheet.py check`). No bespoke card-page builders, no post-build patches, no edits to a vendored copy: a missing feature goes into the module, with a test. Annotation tools (drawing or adjusting boxes or points) are not card pages; they follow "GT page conventions" in that repo's `docs/commands.md`. Never rebuild or re-key a page Jon is part-way through. Archive the page bundle with his exports (`review_sheet.py archive`).

12. **Legacy builders in RampNet.** Recommend leaving them frozen and porting one only when next needed for a new round.
