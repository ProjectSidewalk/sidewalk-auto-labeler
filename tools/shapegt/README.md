# Shape ground-truth tool (issue 252)

A page for drawing outlines on 360-degree photos: vanilla JS plus a local copy of [Pannellum](https://pannellum.org/) 2.5.7
(MIT, `page/lib/COPYING`). It works with no connection. **A backup of a working prototype, not a finished tool:** it is
meant to move to sidewalk-panorama-tools, and no test here runs in CI.

- `page/`: the tool. `labeltypes.js` declares the label types; `sheet.js` lists the photos and holds the rubric.
- `sheet_diverse9_wave*.js`: the photo lists of the two 48-photo sets, for `page/sheet.js`.
- `build_sheet.py`, `build_offline_waves.py`: write the sheets and the offline folders. `checks/`: browser checks (Playwright).
  Both use paths from the machine they were written on and need editing to run elsewhere.
- **Photos are not here.** The page loads each as `<panoDir>/<id>.js`, which sets `window.PANO[id]` to a JPEG data URL.
- The exports are in `docs/data/crosswalk_outline_gt/`.

Designed and built by Claude Fable 5.2; offline support and image adjustments by Claude Opus 5.6 (`claude-opus-5-6`).
