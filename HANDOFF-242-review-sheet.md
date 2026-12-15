# HANDOFF #242: one review-sheet module for card-based GT pages

State on 2026-12-15, end of the Windows session. Everything is pushed; nothing lives only on the Windows box
except the items under "Windows-only" below.

- Issue: ProjectSidewalk/sidewalk-auto-labeler#242 (handoff comment there has the same summary).
- Plan, adversarial review, implementation spec: `242-review-sheet/PLAN-242.md`, `REVIEW-242.md`, `SPEC-242b.md`
  (the spec supersedes the plan where they differ; Jon approved it 2026-12-15).
- Scope (Jon, 2026-12-15): the module is for card-based GT tasks only (crosswalk, curb ramp, NoSidewalk, one
  verdict per card). Bespoke GT tools (interactive panos, AR overlays, bounding boxes) stay welcome.

## Done

- PR #236 (`220-ns-review-sheet-impl`) got two commits: 3bcedf0 (click-hide + Undo/Ctrl+Z, cherry-picked from
  the spot-check branch's 6d4d2c8) and 5572d47 (`tests/test_review_sheet_parity.py`: storage-key pins + wiring).
  CI green. The spot-check branch merges it conflict-free (git merge-tree).
- PR #243 (`242-review-sheet-card-parity`, stacked on #236): export names `<sheet>__<label>__<YYYY-MM-DD_HHMM>.json`,
  zoom click advances, arrows step cards, zoom_img / zoom_img_clean, `n`, captions, rated_at, Hide decided
  remembered, same-bind carry-over across rebuilds, `cw274-rate-*` legacy import, data-URI de-dup, `vendor`.
  One Fable review, fixes in b39d52c. Headless Chrome smoke check clean.
- Verified: Chrome 158 shares one localStorage across all file:// pages (any folder).

## To do

1. Jon hand-tries the large view (click advance, arrows, `m`, Ctrl+Z, Hide decided after reload). Rebuild the
   try page: `python 242-review-sheet/smoke_build.py <labeler checkout on 242-review-sheet-card-parity> out.html`
   (needs PIL). `smoke_seed_legacy.html` seeds an old-format crosswalk save to test the import.
2. Jon merges #236, then #243 (`gh pr merge --merge`).
3. RampNet port of `score_274.py cards` (between crosswalk rounds; never rebuild a page Jon is mid-way through):
   push d42f9d7c first, `review_sheet.py vendor` into RampNet, use `legacy_import`, keep the 13-column CSV via
   a converter. `gallery` only when next needed. Curb-ramp `gt_gallery.py` moves over when next used.
4. Global CLAUDE.md rule (dotfiles `claude/CLAUDE.md`) after #243 merges: card pages only, bespoke tools fine.
5. When the spot-check branch meets the new module: its `score` default filename (`verdicts__<rater>.json`)
   must switch to `newest_export` or be given `--verdicts`.

## Windows-only (not in git)

- `D:\Git\sal-scratch-keep\autolabel_scaling\...`: `add_undo.py`, `gt_benchmark/build_page_v2.py`,
  `juneau_rated_primary/from_klone/s8tools/score_274.py` (same as d42f9d7c apart from line endings).
- RampNet commit d42f9d7c on `crosswalk-s8` (local worktree `D:\Git\RampNet-wt\crosswalk-s8`), unpushed.
