# REVIEW-242: adversarial review of PLAN-242.md

Reviewer: Opus 5.5 (claude-opus-5-5), 2026-12-15. Read-only. Simulated merges used `git commit-tree` on a temporary
index (dangling objects only, no refs). Tests were run from a `git archive` copy in scratchpad/sc, with no worktree.

## Verified claims

- 6d4d2c8 cherry-picks cleanly onto d77dad2. `git diff d77dad2 6d4d2c8^ -- <4 module files>` is empty.
- The spot-check module files are exactly #236 plus 6d4d2c8. `git diff 6d4d2c8 origin/220-teacher-spotcheck -- <4 files>`
  is empty, and 0a06784 copied them wholesale.
- `rsParse` on a flat `cw274-rate-*` blob returns zero cards. `v.cards` is undefined, so `cards = {}` (rs.js:80-101).
- `rsResolve` toggles: `action.toggle && cur === action.verdict` becomes clear (rs.js:169).
- The data-meta leak is real. `card_figure` puts conf, city, mode, year and stratum into `data-meta` (score_274.py:973);
  `--blind` changes only `cap` (score_274.py:1258).
- d42f9d7c is unpushed: `git status -sb` shows `[ahead 1]`.
- Module tests pass on the spot-check bytes: 30 passed. The one failure is tilt data that my partial archive did not
  copy, not the module.

## Objections

1. **BLOCKING: the plan gets the conflict picture wrong and so picks the costly branch route.**
   - `git merge-tree origin/220-teacher-spotcheck origin/220-ns-review-sheet-impl` conflicts in only 3 files:
     review_sheet.js, review_sheet.py and test_review_sheet.py. `review_sheet_page.html`, `CLAUDE.md` and
     `docs/commands.md` auto-merge, which contradicts corrections 5 and 9.
   - Simulation: put 6d4d2c8 onto `220-ns-review-sheet-impl` itself (#236), merge that into main, then merge the
     spot-check tip. Result: **zero conflicts**, because both sides make byte-identical changes.
   - The plan's route (#236 as is, then a separate PR A) leaves 3 certain conflicts.
   - Fix: push the 6d4d2c8 cherry-pick (plus key pins) onto #236's branch. That drops PR A as a separate PR and drops
     the "take main's" resolution recipe.
   - Fallback if #236 must stay frozen: a module-only PR from **main**, carrying the spot-check's exact bytes.
     - Simulated: spot-check then merges clean. #236 conflicts in 3 files, and the resolution is to take main's.
     - All four #236 module commits (997f9a5, 873fa8a, 71b236e, 2e9037e) touch only the 4 module files.
       `main:module == merge-base:module`, so this route does not need #233 or #234 (8,478 lines of NoSidewalk science)
       merged first. Decision 1 ("merge #233/#234/#236 first") is therefore an unnecessary gate.

2. **BLOCKING: Decision 3 (keep items-hash keys, carry verdicts via "Jon exports, then rebuild with --prefill") breaks a
   live crosswalk workflow and puts the work on Jon.**
   - `add_undo.py:5-6` says pages are rebuilt mid-round with added cards ("when arm A seed 4's cards are added").
   - The label-only key `cw274-rate-<label>` is what makes that safe today.
   - On the module, every such rebuild orphans the state. Only Jon can run the export, so each rebuild becomes a
     "stop and export" chore for the rater.
   - The issue says "Keep each page's storage key stable".
   - Leaner fix: the module already finds same-sheet earlier keys (`rsOrphans`, rs.js:604, with a banner at rs.js:1515).
     On boot with an absent key, carry each orphan's verdicts over for card ids in the current list, then show a
     banner. This needs no Jon action and keeps items-hash integrity for exports.
   - The legacy `cw274-rate-*` importer becomes one more source for the same function.

3. **SHOULD-FIX: prefill has two mechanisms.**
   - The plan puts a prefill overlay inside `rsParse` (every read path: storage events, orphans, update) and *also*
     a one-time write at boot for the legacy importer.
   - The stated reason against a one-time write, that "an in-memory prefill would be dropped", does not apply to a
     write to storage. The plan does exactly that for the importer.
   - Use one path: on boot, write once to any id that has no stored entry.
   - Also, undo must restore `prefilled` exactly. The plan strips it on restore, which turns an undone carried
     verdict into a false "Jon's own" verdict. `rsUndoPush` and `restore` must carry the flag.

4. **SHOULD-FIX: the "keep the module's" behaviour recommendations (Decision 6) are framed backwards for this issue.**
   - **Repeat digit:** the difference is mostly moot. In both UIs a digit moves focus on (score_274.py:1062,
     lbRate→lbStep; the module's `advance`), so a repeated digit lands on the *next* card. Tell Jon only "0 clears".
   - **Zoom click:** this one Jon will feel. Crosswalk `lbRate` rates and steps on (score_274.py:1092). In the module,
     a zoom click stays (rs.js:1420-1427), even under Hide decided, where it hides the grid card but leaves the zoom on
     it.
     - That is inconsistent with the module's own grid click, which advances (rs.js:1117).
     - Proposed: under Hide decided, a zoom click advances like a digit. Ask Jon; don't recommend against his habit.
   - **Missing from the table:** the module forces Hide decided off on every load (rs.js `$('rs-hide').checked = false`,
     N15). The crosswalk page lets the browser restore the box.
     - Jon would re-tick it on every reload. Remember it in `reviewsheet-prefs` (already used for shortcuts).
   - **Also missing:** the per-kind progress counts and the kind border colours (fp/fn/tp).

5. **SHOULD-FIX: the PR stack is over-built for a lean repo with a single, slow merger.**
   - A→B1→B2→C→D is serial, and each step opens only after its base merges. At Jon's merge latency that is weeks.
   - Speculative pieces to cut or defer to an issue:
     - the `archive` command (it is `cp` + `sha256sum` + `tar`; a 4-line docs recipe does it);
     - the `demo` command (`test_rendered_page` already builds a page; a 5-line snippet in the PR does the hand check);
     - `RS_VERSION`/`MODULE_VERSION` integers plus a test that they agree (manual bumps drift; the js sha8 alone is
       automatic);
     - export `build.id` and `counts` (the archived page HTML already pins the JS);
     - `check --against` and the "commit must be on origin/main" refusal;
     - the runtime self-check that **raises** inside `build_card_sheet`. That is hostile: a CRLF or editor touch on
       klone blocks a page build at a bad moment. A consumer-repo test that compares the manifest sha256s is enough.
   - Keep: the hash pins (cheap, guard the key), `vendor` writing a manifest, B1 and B2 features (needed for the
     port).

6. **SHOULD-FIX: the parity wiring test duplicates and over-pins.**
   - The "exactly one `id=rs-undo` / `rs-hide`" check is already enforced. `test_rendered_page` collects every
     `$('…')` id from the JS and asserts each appears once (test_review_sheet.py:388-392).
   - Pinning `rate(id, b.dataset.verdict, true)` and `rsClickHides(state, id, hideOn)` by regex breaks on a variable
     rename. The precedent (test_review_sheet.py:827-843) pins exact glue strings only where a review found a bug.
   - Leaner, and robust to refactors:
     - assert that the `rsMount` body calls each feature function (`rsClickHides(` twice, `rsUndoPush(`, `rsUndoPop(`,
       `rsUndoAction(`, `rsResolve` via `rsCommit`);
     - assert `a.type === 'undo'`.
   - Caveat: the #242 failure was missing *features* plus a builder that bypassed the module. No module test catches
     a bypass; only the rule and the consumer-side manifest test do.

7. **SHOULD-FIX: the rule text (Decision 11 / F) is inconsistent with the plan and with existing standing rules.**
   - It cites `review_sheet.py vendor`, `check` and `archive`, but F "waits on A merged". Those commands land in C and D.
   - It says nothing about RampNet `scripts/gt_gallery.py`, the standard **CurbRamp** GT page, which is one verdict per
     detection (memory `gt-tools-local-html.md`, 2026-12-08 addendum). As written, the rule sweeps it in or leaves it
     ambiguous. Name it: exempt, or "port when next used".
   - The project memories contradict each other: `gt-tools-local-html.md` says crosswalk = `score_274.py cards`;
     `rating-pages-use-review-sheet.md` says score_274 is legacy. The plan must update both, or the next agent follows
     the stale one.
   - Add one line: "on the module, a rebuild with a changed card list re-keys the page" (or drop the line once
     objection 2's carry-over lands).

8. **SHOULD-FIX: the file:// localStorage question has no owner.**
   - The plan says "unverified" and moves on. Ask Jon which browser he rates in.
   - The implementer checks it in that browser with a throwaway profile: two files in different directories, write in
     one, read in the other. Record the result in the PR.
   - Note: if Chrome shares one file:// origin, every local GT page shares one quota, and each undo stack (500 entries)
     adds to it.

9. **SHOULD-FIX: Decision 4 (gallery as one sheet per kind) turns one page into two or three for Jon.**
   - First confirm whether `gallery` is still used in s8. If it is not, drop it.
   - If it is, per-card verdict sets in the module (verdicts on the card config; `rsKeyAction` takes the card's list)
     may be smaller than the burden of extra pages.

10. **NIT: correction 7 is overstated.** `build_page_v2.py` path-imports `geo` and `select_intersections`
    (build_page_v2.py:34-36), not `review_sheet`. The risk applies only to future consumers.

11. **NIT: the stack is incomplete.** #236's ancestry also contains #235 (`d89769c` merges `220-ns-review-sheet`).
    "Merge #233, #234, #236" omits #235.

12. **NIT: E's private `cards_<label>.csv` fix for data-meta is good**, but the leak matters only to an AI pre-screener
    reading the HTML, not to Jon. Label it accordingly, and keep the 13-column CSV converter pinned (the plan does).

## Recommended smaller plan

1. Cherry-pick 6d4d2c8 onto PR #236's branch, with literal pins for `items_sha`, `bind` and `rsStateKey`. The spot-check
   stack then merges main conflict-free; this was simulated. If #236 must stay frozen, use a module-only PR from main
   with the spot-check's exact bytes instead. Either way, there is no wait on #233 or #234.
2. In the same commit, add a light wiring test: `rsMount` calls each feature function and maps `undo`. Leave out the
   duplicate id checks.
3. PR 2 (module, one PR):
   - carry-over from same-sheet orphan keys plus the legacy `cw274-rate-*` key, written once at boot, banner,
     `prefilled` flag round-tripped through undo;
   - `rated_at`;
   - `zoom_img` and its clean variant, card stepping, the `n` key, caption, data-URI de-dup;
   - Hide decided remembered;
   - zoom click advances under Hide decided, if Jon agrees.
4. PR 2 also adds `review_sheet.py vendor DEST`, which copies 4 files plus a `VENDOR.json` of sha256s. Add a docs
   recipe for consumer tests and for archiving (`cp` + `sha256sum`). No archive, demo or check command, no runtime
   raise, no version integers.
5. The implementer verifies file:// storage sharing in Jon's browser and records it.
6. RampNet port, between rounds: vendor, add a manifest test, port `cards` only. Push d42f9d7c first. Decide on
   `gallery` only if it is still used.
7. Rule in global CLAUDE.md after PR 2 merges. It names `gt_gallery.py`'s status and cites only commands that exist.
   Update both conflicting memories at the same time.
8. Questions for Jon:
   - Should a zoom click advance?
   - Is `gallery` still needed?
   - Which browser does he rate in?
