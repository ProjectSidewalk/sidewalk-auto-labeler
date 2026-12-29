# NoCurbRamp labels from absent corners (#169)

`scripts/corner_labels.py` turns intersection corners without a curb ramp into NoCurbRamp labels that
`send_to_ps.py` accepts. There is no model: the "detector" is a rule over the corner table of
[corner-inventory.md](corner-inventory.md). `scripts/nocurbramp_place.py` then moves each label onto the
curb ([nocurbramp-placement-d2.md](nocurbramp-placement-d2.md)). Never send a label that was not placed.
Tests: `tests/test_corner_labels.py`, `tests/test_nocurbramp_place.py`.

**Nothing from this rule is on a production server.** Six smoke labels (89735 to 89740) are on the
Vancouver test server; they came from the earlier placement, not from D2.

## Definition

Jon Froehlich, 2026-11-05: *"is there a sidewalk at the corner and does it have a curb ramp? If not, the
corner is 'missing a curb ramp' and needs a NoCurbRamp label."* A stricter definition (also somewhere to
cross to, and a marked or controlled crossing) was rejected: it hides the corners where the city never
finished the pedestrian network.

## From corner to label (`build`)

A corner gets one proposal when all of these hold:

- its state under `--arm` / `--variant` (default `fusion/primary`) is `absent`: seen from a panorama
  within 25 m, with no fused ramp in its sector;
- the city's ramp inventory does not exclude it (`--na-read`, below);
- a sidewalk reaches it within 10 m, when a sidewalk file is given (`--sidewalk-presence`);
- a panorama 3 to 25 m away can carry the label, in any direction.

The corner table should be a `corner_inventory.py build --split-wide` table, so that the far side of a T
is two corners. For Vancouver the unsplit table is refused (`--allow-unpinned` builds on it, recorded).

**The NA read.** Vancouver's inventory holds `NA` points with no ramp type. `discount` reads them as the
city's record of no ramp; `count` lets any point exclude the corner. Gallery 243 settled `discount`
(PR #180): Jon, rating blind, found 39 of 39 decided units with such points without a ramp.

**Panorama.** Among the 3 nearest candidates the newest capture wins. Up to four runner-ups are kept;
placement reads the first when the chosen view is blocked.

**Label point.** `--label-point site-median` (default) puts the point on the corner's bisector at the
intersection's median centre-to-ramp distance, else its street type's, less 0.8 m. It is where D2 starts
looking for the curb.

**The sidewalk file is a local input.** Pass a path outside the checkout and write the build outside it
too. `build.json` keeps the file's path and sha256. `unlabeled.csv` lists the corners it dropped, so it
repeats the file corner by corner and must not be committed.

## Export and guards

`export` writes one line per panorama and one detection per corner through `main.build_output_line`. It
refuses proposals that do not match the `build.json` (or `proposals.placed.json`) beside them, inputs that
changed since the build, and a build or placement made from uncommitted code. It leaves out corners already
sent to the server it is for (`runs/_sent_corners/`, [commands.md](commands.md)) and corners that are not
residential. `rank` joins
validator-ai's ranked CSV to order a review; it drops nothing.

The registry's NoCurbRamp spec has `module=None`, so `main.py --types NoCurbRamp` stops with a pointer to
the script. Every label carries confidence 1.0 and the thresholds are 0.5: the rule is yes or no, and a
graded confidence would claim a calibration nobody measured. `mask_rig` is False, because the pixel is a
curb seen in the panorama, not a heatmap peak. `model_id` is `corner-rule@<commit>`.

## Is the corner really without a ramp?

Vancouver, WA, one rater, 100 corners drawn at random from the proposals and rated blind by Jon on
2026-11-11 (66 residential, 34 arterial):

| absent | present | can't tell | precision [Wilson 95%] | also has a sidewalk |
|---:|---:|---:|---|---|
| 96 | 1 | 3 | **0.990 [0.944, 0.998]** | 0.938 [0.872, 0.971] |

The bar was 0.90 with a lower bound of 0.85 on at least 100 decided corners. Only 97 were decided, so the
test as written was not scored. The pass is an amendment declared after the ratings were seen; it holds
whatever the 3 missing answers were.

**Residential corners only, for now.** Jon's notes call 22 of the 34 arterial corners not a safe place to
cross, so a missing ramp is often not the right label there. `draw` and `place` take residential corners unless
asked, and `export` never writes another placed corner (`SEND_STRATA`).

## Limits

- One city and one rater. The corners come from panoramas in the Project Sidewalk store, which are the
  ones people labeled.
- On a wide arterial the corner point can fall in the roadway.
- A label says that no ramp was found. It does not say that people are expected to cross there.

The ratings, galleries and build outputs behind these numbers are not in the repo.
