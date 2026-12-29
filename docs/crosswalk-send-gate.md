# Crosswalk send gate

`crosswalk_s4` fires on anything that looks like zebra paint. On Mapillary that includes the
capture vehicle's own roof, brick and paver sidewalks, stop text and stop lines, shadows and
parking stripes. The send gate is a second, independent model in front of submission: a
Crosswalk label goes to Project Sidewalk only when a semantic segmenter also sees crosswalk
paint where the label sits. CurbRamp is untouched.

Code: `crosswalk_gate.py` (torch-free: rule, gate file, verdicts),
`scripts/build_crosswalk_gate.py` (the GPU build step), `send_to_ps.py` (applies it and records
it), `DetectorSpec.send_gate` (`detectors/registry.py`). Tests:
`tests/test_crosswalk_gate.py`. Commands: [commands.md](commands.md#crosswalk-send-gate).

## The rule (`crosswalk_gate_v1`)

Frozen on Juneau on 2026-12-08 (overnight E1), then applied unchanged to the Rio Linda and
Richmond rating pages before Jon rated them. The precision figures below are scored with the
verdicts this code produces as it ships. Those differ from the frozen verdicts on 4 rated cards,
because the frozen run saved each pano as a JPEG before segmenting it
(see [Pixels](#pixels-why-the-shipped-verdicts-differ-from-the-frozen-ones)).

- **Segmenter:** Mask2Former swin-large Mapillary Vistas,
  `facebook/mask2former-swin-large-mapillary-vistas-semantic` at revision
  `4772b6bf101d91f2534c106dc524d906aeb3c68a`. Crosswalk = Vistas classes 8 ("Crosswalk - Plain")
  and 23 ("Lane Marking - Crosswalk").
- **Views:** six 90° × 90° views at yaws 0, 60, …, 300, pitched −30°, 1024 × 1024 each, from the
  pano capped at 4096 px wide. Every crosswalk pixel of every view is projected into one
  2048 × 1024 pano-frame mask.
- **Keep** a Crosswalk detection iff a mask pixel lies within **0.02**, Euclidean in normalized
  (x, y), with x wrapped at the 360° seam.
- **No pixels** (the pano could not be fetched or read, after the build step's retries): the
  detection is **dropped**, on every source (Jon, 2026-12-08). The gate file lists every such
  pano, and the send refuses the gate until it is rebuilt or `--drop-ungated` is given (below).

The overnight E2 static rule (a capture-vehicle part fixed in the camera frame across a
sequence) is not part of the send path: once the segmenter has run it adds nothing, and Jon
chose to drop labels without pixels rather than fall back to it.

## The contract

- `scripts/build_crosswalk_gate.py runs/<name>` writes `crosswalk_gate.json` beside
  `results.jsonl` (`<stem>.crosswalk_gate.json` beside any other file). It holds one verdict per
  Crosswalk candidate (every stored Crosswalk detection at or above 0.23), plus the rule, the
  segmenter revision, the results file's sha256 and byte length, the software and device the
  distances came from (`environments`: torch, transformers, CUDA, GPU, dtype), and `no_pixels`:
  every pano it could not judge, with the reason. A retryable fetch failure is retried
  (`--fetch-retries`, default 3, with backoff) before a pano is listed there; the run ends by
  saying how many panos and sendable labels it could not gate. A pano without pixels is never
  reused from the build cache, so every re-run tries it again (fetching, or a completed
  `--store`). Retry before the first send: see "one set of verdicts" below.
- **Where the pixels came from (#238).** Some store files are not the whole panorama
  (mostly 13312×6656 recorded as 16384×8192, and the reverse), so a mask made on one is in the
  wrong place. `store_frame.py` refuses any file whose shape is not the recorded one, or, from
  5000 px up, whose width is not the recorded width times a power of two. The build never measures such a file, or one that does not decode: it
  fetches the pano instead, or lists it (`wrong frame in --store`, `unreadable in --store`). Each
  cache entry records its origin (`pixels`: `store` or `source`, with a store file's
  `native_size`), and is reused on that alone, whatever the store or the source hold later.
  - An entry cached before origins were recorded cannot be cleared by a store repaired since. If
    the pano is recorded at 16384×8192 or 13312×6656 (every full-size GSV pano) or 3328×1664 it is measured
    again, once; with no pixels to do so it is listed as a `legacy measurement of unknown pixel
    origin` and its labels drop. At any other recorded size it is reused.
  - Exception: entries on the lines a started, gated campaign is bound to (the largest
    `verdicts_lines` of any endpoint with sent lines) are kept, so its verdicts do not move. A
    campaign to the **test server** counts too. The build's `KEPT, unverified` line names the
    endpoints.
  - **Before the first prod send**, if only a test campaign binds them, rebuild with
    `--remeasure-despite <test endpoint>`: those entries are measured again, and
    their labels drop if there are no pixels to do it with. Entries that an endpoint not named is
    also bound to stay kept. If a verdict changes, the named campaign can no longer resume.
    The build warns, and the gate file keeps `remeasured_despite` (endpoints, panos, verdicts
    changed), also after later rebuilds.
  - The gate file counts panos by origin in `pixel_origins`: `store`, `source`, `legacy` (reused,
    cannot be a wrong frame) and `legacy_kept_started` (kept, unverified). `send_to_ps.py` does
    not check it. A rebuilt gate always has a new sha256, so a resume goes through the verdict
    comparison below, as before.
- The gate file is **tracked in git** (whitelisted in `.gitignore`, like `position_check.json`):
  it is the record of which detections a gated campaign sent. Its build cache
  (`*.crosswalk_gate.json.cache.jsonl`) is not.
- `send_to_ps.py` refuses a Crosswalk send whose gate is missing, unreadable, malformed, built
  from another version of the file, built under another rule, or built at a higher floor than
  the send's `--min-confidence`. It drops every detection the gate drops, after the confidence,
  rig-mask and range-gate filters, and prints "Held back by the send gate" with the count. A
  detection the gate holds no verdict for (or holds one for another point) stops the run with
  an error; nothing of that line is sent or marked.
- **Panos without pixels.** A gate that lists any is refused unless `--drop-ungated` is given.
  With it, their labels are dropped, and the record's `crosswalk_gate.ungated_dropped` keeps
  the flag, the number of labels the sent lines lost (at the campaign's own floor, rig mask and
  range gate, recounted like `labels_submitted`), and those panos' ids. It is carried over when
  a later gate judges those panos after all. PS is insert-only, so a
  label dropped from a sent line is not sent later; rebuilding the gate first is the default.
- The submission record's campaign entry (the endpoint entry of a Crosswalk-only file,
  `types.Crosswalk` of a multi-type one) gains `crosswalk_gate`: the rule, radius, segmenter
  (id, revision, classes, views), the no-pixels policy, the gate file name and sha256, a digest
  of the keep/drop verdicts on the lines the record covers (`verdicts_sha256`,
  `verdicts_lines`), and the gate's counts. Labels are recounted through the same gate.
- **One campaign, one rule, one set of verdicts.** Resuming a campaign under another rule is
  refused, like a changed `--min-confidence`. A campaign is also bound to its gate's verdicts on
  **every line the results file had when the record was last written, sent or not**
  (`verdicts_sha256` over `verdicts_lines`). A gate file other than the recorded one (rebuilt
  after a gap-fill append, a retried fetch, or on another machine) resumes the campaign only if
  it judges all of those lines exactly as the recorded gate did; lines appended since the last
  write are free. A record without a digest, or without `crosswalk_gate` at all (sent before
  the gate existed, which reads as ungated), refuses a rebuilt gate. This whole-file binding is
  decision 10.
- **After a partial send** (a `--limit` canary, an interrupt) a rebuild must reproduce every
  verdict in the file, including on lines not yet sent. So retry fetches before the first send.
  When a resume is refused: if the results file is unchanged, restore the gate file the
  campaign was sent under (it is tracked in git) and resume with it, with `--drop-ungated` if
  it lists panos without pixels. After a gap-fill append, rebuild on the machine whose
  `crosswalk_gate.json.cache.jsonl` holds the earlier distances, so only the new panos are
  measured. A pano that has gained pixels since changes its verdict either way. Otherwise start a
  new campaign under a new name, or hand-check and use `--ignore-submission-guard`.
- `--no-crosswalk-gate` sends Crosswalk ungated and records `{overridden, reason}`. That is how
  a campaign sent before the gate (Juneau's -test campaign) is finished.
- A dry run applies a gate that loads (dropping its no-pixel labels) and otherwise previews
  ungated. Wherever a real run would refuse (no gate, no-pixel panos without the flag, another
  rule or other verdicts than the record's), it says so.
- A CurbRamp-only file is byte-identical to before (`tests/test_multitype_submit.py`'s pin).

## One label per crosswalk (`--one-per-crossing`, issue #210)

Opt-in. **For towns with no AI Crosswalk labels yet, and not to be used for a send: the Los
Angeles test ended undecided (2026-12-25).** The detector fires several times on one crosswalk, in
every pano that passes it. `scripts/crosswalk_grouping.py` (CPU) groups the detections the paint gate keeps into
crossings, picks one stored detection for each, and writes `crosswalk_grouped_gate.json`: this
gate file with every other detection set to `keep: false`. No pixel moves, so the paint verdict
on a pick stays valid.

- **Evidence.** Arm H of #228, frozen 2026-12-24, on three small Virginia towns against one
  state's inventory, with no human rating. Harrisonburg on the file's own positions: 605 labels
  sent, 591 after the server's grouping; within 8 m, recall .878 and precision .585. That read
  was made for information after the pre-registered one. `tests/test_crosswalk_grouping.py`
  pins its picks. Only Mapillary was measured; `--allow-source` overrides, recorded.
- **Most of the gain is from sending fewer labels.** Plain distance clustering that sends as many labels
  gets about 90% of it at 8 m. Share of crossings with exactly one label, for today's labels / that
  clustering / this grouping: Harrisonburg .087 / .754 / .814 (the registered read, at corrected
  positions: 602 labels sent), Los Angeles .090 / .696 / .767 (the files' own positions). The
  grouping's own part is mostly recall within 5 m: +.107 in Harrisonburg, +.173 in Los Angeles.
- **Los Angeles: undecided** (13 areas, 421 crossings, city record as truth). Within 8 m, recall .841
  against .881 for today's labels, precision .434 against .119. Six of seven bars passed. The seventh
  needs a person: 71 of 995 labels lie over 60 m from any recorded crosswalk, and nobody has rated
  them. A point on every street corner, with no detector, gives exactly one label more often (.812),
  and plain clustering with its own stopping rule is level on F1 (.578 against .573).
- **Order.** Confidence floor, rig mask, range gate, paint gate, grouping, then with
  `--second-view` a crossing only one pano detected is dropped where 5 or more were within 15 m.
- **Cut-off.** The paint gate must have been built at the cut-off of the model that made the
  detections: `cut_off` in its `detectors/checkpoints.py` row (crosswalk_s4: 0.23, the default). Any
  other is refused, as are a model without one and a file from two models. Before, a gate built at
  0.23 for a newer model silently lost that model's marks between its own cut-off and 0.23. The
  grouping's settings were chosen on crosswalk_s4's scores and are the same for every model.
- **Every mark is counted.** The command prints, and the file stores in `grouping_build.marks`, how
  many Crosswalk detections of the results file are sent and why each other one is not. The counts
  must add up to the whole file or nothing is written. Harrisonburg: 20,097 detections = 605 sent +
  7,994 under the cut-off + 20 on the vehicle + 2,378 beyond the range gate + 1,448 without paint +
  742 in no crossing (too little support) + 6,910 on a crossing another detection labels.
- **Streets** are the position check's `osm_streets.json`, fetched if missing or unusable. Refused: no usable street, ways
  without their nodes, a query box that does not cover the panos. A file that is partial for
  another reason cannot be detected; missing streets cost some recall and change most picks.
  `--osm` names another file; it is refused once a grouped file exists, whose picks are carried over.
- **Build once, and commit the file before the first send.** Picks reproduce only bit for bit: a
  rebuild on another machine or numpy version can move a few. A send that has started refuses it.
  Retry panos without pixels first: they count as viewers but can give no pick.
- **A campaign keeps its picks.** Its record entry (rule, settings, verdicts) is written before
  every run's first POST, so a killed run resumes only the way it started; no option overrides
  that, however the server's address is written. A server is its host here: scheme, port and letter
  case do not count, so one file cannot go grouped to one address of a host and ungrouped to another.
  Do not send one file grouped to two addresses of a host either (two test servers on one machine, or
  `http` and `https` of one server). It is refused while the first one's sidecar is in place, and moving
  that aside with `--ignore-submission-guard` lifts the guards that stop a repeat. Two names for one machine (an alias, its IP address) are two
  hosts: nothing sent to one is seen by a send to the other, grouped or not, unless this file's own
  sidecar is still in place. Always send to the same name. A grouped send also refuses beside any other
  Crosswalk campaign recorded for the host, a record it cannot read, and sidecar lines that no record
  counts: a send killed or still running, or a sidecar moved aside under a name that still ends in `.submitted`.
  It looks beside the file and through every `runs/` folder the file is reached by, this checkout's
  and the current folder's. The refusal lists all it found, because one
  `--ignore-submission-guard` overrides them all: check that each covers other streets. A neighbour
  file that cannot be read is one entry in that list.
- **An ungrouped send never goes beside a grouped file,** with no override. The sidecar is not in git and
  the record may not have been committed, so on another machine `crosswalk_grouped_gate.json` can be the
  only trace of a grouped campaign. If one was sent, restore the record and its sidecar (copy the sidecar
  from the machine that sent) and go on grouped. Until both are back, send nothing: with both gone,
  `--one-per-crossing` alone would send every line again, and with only the record back,
  `--ignore-submission-guard` would. If none was, move the file away. A grouped send is refused, too,
  when lines are marked sent that the record's entry for this exact address does not record as grouped.
- **Not caught:** labels sent from elsewhere, with no record or sidecar here; a copy of the results
  file under another name, which looks for a grouped file of its own name; and this file's own grouped
  campaign sent grouped again when its record and sidecar are both gone, which nothing here tells from a
  first send. With a readable record and the sidecar missing or short, or an unreadable record and no
  sidecar, the send is refused, but `--ignore-submission-guard` lifts that and every line the sidecar
  lacks goes out again. In all these cases only the server's 409 (v11.19.0 and later) refuses the repeat, pano by pano.
- **Backing out.** A grouped run whose every POST failed leaves an entry with 0 lines, which refuses
  an ungrouped send. Settle any `N?` mark in the sidecar as the message says. If the sidecar is
  then empty, delete that entry from `.submission.json` and move `crosswalk_grouped_gate.json` away: an
  ungrouped send is refused as long as it lies there.
- **Appends send no crosswalk labels.** After an append, rebuild both gates and keep the old grouped
  file: its picks are copied, and every detection on an appended pano is held back and counted
  (`appended_not_sent`). A crosswalk only those panos show gets no label.
- The send also refuses a grouped file not built from the paint gate beside it, or at another
  `--min-confidence`.
- **Not handled:** GPS lag. Labels are grouped where the file puts the panos, which is where the
  server will put them; do not group a contributor the position check shows lagging.

## Evidence

### Juneau: where the rule was frozen (Jon's votes)

From the overnight E1 run: 79-label stratified random sample weighted to the 3,579 labels as
sent, bootstrap 95% intervals.

| Rule | Weighted precision [95%] | Real crosswalks kept | Labels kept |
|---|---|---|---|
| s4 as sent (≥ 0.23, rig mask, 5.625° range gate) | 0.722 [0.644, 0.785] | 1.00 | 3,579 |
| Gate, radius 0.02 | 0.958 [0.893, 1.0] | 0.967 [0.912, 1.0] | 2,411 |

The gate removed every voted capture-car roof (52), brick sidewalk (40), shadow (11), stair (6)
and parking stripe (5) label. The 0.02 radius was set on this city.

### Prospective: Rio Linda and Richmond (blind ratings, 2026-12-08)

The gate's verdict on every card of the two pages was committed before any rating (commit
`172c2ea` on `crosswalk-overnight-2026-12-08`; the freeze file is copied here, sha256
`0cd9d7f9…`). Jon rated the pages blind. "Unsure" cards are left out.

**Rio Linda** (Mapillary, Labpano truck; 90 cards stratified static / non-static, 89 decided):

| Rule | Precision [95%] | Cards | Real crosswalks kept | Labels kept (est.) |
|---|---|---|---|---|
| As sent | 0.049 [0.03, 0.30] | static 0/10, non-static 25/79 | 1.00 [0.87, 1.00] | 12,595 |
| **Gate (shipped verdicts)** | **0.719 [0.55, 0.84]** | 23/32 kept are crosswalks | **0.92 [0.75, 0.98]** | ~796 |
| Gate, frozen verdicts (JPEG round trip) | 0.767 [0.59, 0.88] | 23/30 | 0.92 [0.75, 0.98] | ~747 |
| Mapillary-detection gate (reference) | 0.789 [0.57, 0.92] | 15/19 | 0.60 [0.41, 0.77] | ~473 |

Intervals are 95% Wilson, per stratum, combined by stratum weight (the scorer's docstring). The
as-sent interval is wide because the static stratum, 84% of the labels, is 0/10.

**The gate's precision here is measured on the non-static stratum only.** The gate kept none of
the 10 static cards, so the static stratum adds nothing to the estimate. The city-wide count of
labels the gate keeps, computed from every label rather than estimated from the page, is 1,030
(6.3 per 100 panos) against the page's ~796, so some kept labels do fall in the static
stratum, and their precision is unmeasured. The page's strata come from the sampling script's static rule
(tolerance 0.015, at least 3 frames, 15 m apart, in `sample_rio_linda_strat.json`), not from any
rule the send path applies. The 9 kept non-crosswalks are real road paint that looks like a crosswalk: two
striped speed bumps, two stop lines, a stop line with STOP text, STOP text with a lane marker,
a green bike-lane crossing, YIELD triangles and lane lines (Jon's notes in the ratings CSV).
One stop line and the STOP text with a lane marker are the two cards the frozen verdicts
dropped (no crosswalk pixel in reach) and the shipped verdicts keep (0.014 and 0.011). Every
capture-car roof was dropped.

**Richmond** (Mapillary, several rigs; 80 cards, 74 decided):

| Rule | Precision [95%] | Cards | Real crosswalks kept | Labels kept (est.) |
|---|---|---|---|---|
| As sent | 0.635 [0.52, 0.74] | 47/74 | 1.00 [0.92, 1.00] | 34,947 |
| **Gate (shipped verdicts)** | **1.00 [0.92, 1.00]** | 42/42 | **0.89 [0.77, 0.95]** | ~19,835 |
| Gate, frozen verdicts (JPEG round trip) | 1.00 [0.92, 1.00] | 42/42 | 0.89 [0.77, 0.95] | ~19,835 |
| Mapillary-detection gate (reference) | 1.00 [0.89, 1.00] | 30/30 | 0.64 [0.49, 0.76] | ~14,168 |

Intervals are 95% Wilson (one stratum). Of the 6 cards rated "unsure" (left out above), the
gate kept 1. All 27 false alarms on the page (capture-car roofs, brick and cobblestone roads, a bike lane, a
turn lane, driveway entrances, parking stripes) were dropped. 5 of 47 crosswalks were dropped
too: 3 sit just outside the radius (0.021 to 0.030) and 2 have no crosswalk pixel in reach. The
shipped and frozen verdicts each drop 5, but not the same 5: one crosswalk moves inside the
radius (0.028 → 0.019) and another loses its crosswalk segment (0.011 → none). City-wide the
gate keeps 19,273 labels (198.2 per 100 panos).

### Prospective on GSV: Teaneck and St. Louis (blind ratings, 2026-12-09)

The shipped gate's verdicts were frozen before rating, under a pre-registered plan. Every decided card it kept was
a crosswalk (Teaneck 66/66, St. Louis 27/27; pooled Wilson [0.96, 1.00]), and it kept 93 of 96 real crosswalks
(0.969). The 3 cards rated "unsure" were all kept and are left out above; counted as not-crosswalk, the pooled
precision is 93/96 = 0.969. Details in
[crosswalk_gsv_test_20261208/RESULTS.md](crosswalk_gsv_test_20261208/RESULTS.md).

### Effect, city-wide (counts only)

Labels as sent → kept, labels per 100 panos in brackets (of the cities in this table, only Juneau,
Rio Linda and Richmond have ratings). Rio Linda and Richmond are this code's full-city gate files (fresh fetch, klone,
2026-12-09). Honolulu, Delavan and Petersburg are day 2 of the overnight run, on JPEG
round-tripped pixels; on the two cities built both ways that moved the count by 1.2% and 0.3%
(1,018 → 1,030, 19,213 → 19,273). Juneau's pixels are the PS pano store's own JPEGs, the files
its detections were made from; the overnight run read them directly and so does this code with
`--store`, so no round trip is involved there (not rebuilt city-wide with this code).

| City (rig) | As sent | Gate |
|---|---|---|
| Juneau (Trimble MX7, GoPro Max) | 3,579 (67.1) | 2,411 (45.2) |
| Rio Linda (Labpano truck) | 12,595 (76.5) | 1,030 (6.3) |
| Richmond (iSTAR, GoPro Max, others) | 34,947 (359.4) | 19,273 (198.2) |
| Honolulu (hmhtb) | 18,480 (160.7) | 9,473 (82.4) |
| Delavan WI (Ladybug) | 1,303 (29.4) | 955 (21.5) |
| Petersburg VA (TimmonsPavement) | 5,149 (42.6) | 3,759 (31.1) |

### Pixels: why the shipped verdicts differ from the frozen ones

**What differed.** The frozen run (`vistas_pano_gate.py --fetch-mapillary`, overnight day 2)
fetched each pano with the labeler's own `sources.mapillary` (normalized to 4096 × 2048), saved
it to a local store as a **JPEG at quality 95**, and segmented the saved file. The JPEG step was
not part of the rule: the script had been written for Juneau, whose pixels already sit on disk
as JPEGs in the PS pano store, and the Mapillary fetch was added by writing into that store
layout. This code fetches the same way and segments the image in memory, which is also how the
detector saw it (`main.py` never re-encodes). The freeze file records the segmenter, views,
classes and radius, but not that step.

**It is the JPEG step and nothing else** (klone, 2026-12-08/09, this code at `a823da1`):

| Build | Cards matching the frozen verdicts |
|---|---|
| This code on the frozen run's stored JPEGs (`--store … --no-fetch`) | 190 / 190, every distance identical |
| This code, default path (fresh fetch), card panos only | 185 / 190 |
| This code, default path, full city (the gate files above) | 185 / 190, the same 5 cards |

Re-fetching the 5 changed panos and saving each at quality 95 reproduces the stored files byte
for byte, so Mapillary served the same image both times. The re-encode changes 41–74% of the
pixels, by about one grey level on average (at most 63). The segmenter's mask is a hard argmax,
so a faint crosswalk segment can appear or vanish at its edge, and a distance near 0.02 can
cross it.

**How much the verdicts depend on it.** 5 of 190 cards (4 of the 170 rated, plus 1 reserve)
changed, both ways: Rio Linda gained 2 kept false alarms (precision 0.767 → 0.719), and Richmond
swapped one kept crosswalk for another (unchanged). City-wide the kept count moved by 1.2%
(Rio Linda) and 0.3% (Richmond).

**Rebuilding gives the same verdicts on the same pixels; across GPUs it is close but not
exact.** The card-only and full-city fresh builds agree on every candidate on Rio Linda's card
panos (407 of 407). On Richmond's (1,009 candidates) they agree on 1,008: one non-card verdict
flips, and three candidates gain or lose a segment in reach. Those Richmond panos were
segmented on different GPUs in the two builds (A40 vs A100/L40, fp16), and the fetched bytes
are identical, so the GPU and its numerics are the likely cause. An earlier 3-pano check on an
RTX 3070 had found no flips in 21 candidates, which is too few to see a rate like this. The gate
file records the stack each distance came from (`environments`), and decision 10 makes a
rebuild that changes any recorded verdict refuse, so a resume can never silently send under
different verdicts.

**Takeaway.** A verdict near the radius depends on exactly which pixels and which GPU produced
it. The precision figures here are scored with the verdicts of the code that ships, and the
frozen ones are kept beside them for the record. A future freeze should run the code that will
ship, on the pixel path it will use.

## Decisions

Numbered as in the PR description. Decided by Jon, 2026-12-08:

1. **No pixels: drop, on every source**, Mapillary included; no static-rule fallback. The build
   step retries failed fetches and reports how many labels it could not gate; the send refuses
   a gate with any such pano unless `--drop-ungated`, which is recorded. No pano lacked pixels
   in any city measured so far.
2. **Live cities:** the gate applies to new campaigns. Juneau's ungated -test campaign resumes
   only under `--no-crosswalk-gate`.
3. **The Mapillary-detection probe file stays out of the repo** (archived on the lab share); the
   reference rows reproduce only with `--probe`.
4. **The gate is required for Crosswalk on every source.** The segmenter step is
   source-agnostic, but all the evidence is Mapillary. (Superseded 2026-12-09: the gate has
   since been tested on GSV, in Teaneck and St. Louis; see "Prospective on GSV" above.)

Still provisional:

5. **Adopt the gate** on the strength of the two prospective pages above (Rio Linda and
   Richmond; since 2026-12-09 also the two GSV cities, Teaneck and St. Louis).
6. **Radius 0.02**, as frozen on Juneau and applied unchanged to the prospective pages.
7. **The breaker** (a sequence-level quarantine flag from the overnight E2) is not built: as
   frozen on Juneau it trips 12–35% of sequences elsewhere.
8. **Where the build step runs:** klone GPU. Fetched pixels are not kept.
9. Every send remains per-operation and Jon's.

Decided by Jon after the closing check, 2026-12-08:

10. **A campaign is bound to the verdicts of the whole file** as of its last record write, not
    only of the lines it sent: a rebuilt gate must match on every label. It fails closed and is
    simple to state; the cost is that a rebuild after a partial send must reproduce every
    verdict (see "After a partial send"). The alternative, not built: bind only the sent lines
    (the sidecar's line set, which is what the recount reads), so a canary followed by a
    rebuild that changes unsent lines resumes.

## Not done

- `coverage_check.py`, `review_order.py` and `position_check.campaigns_for` replay a campaign
  without its send gate, so for a gated Crosswalk campaign they count the labels before the gate.
  Their "is the pano live" answers are unaffected (a gated pano is still sent, with fewer labels).
- Juneau, Honolulu, Delavan and Petersburg have no gate file built with this code yet (Rio
  Linda and Richmond do, on klone, 2026-12-09; not committed, since neither city has a gated
  campaign).

## Replication

```bash
# The two prospective tables from the committed evidence: the shipped-verdict gate rows...
D=docs/figures/crosswalk-send-gate/data
python scripts/crosswalk_gate_score.py --page rio_linda_strat --notes --freeze $D/shipped_verdicts_rating_pages_2026-12-09.json
python scripts/crosswalk_gate_score.py --page richmond --notes --freeze $D/shipped_verdicts_rating_pages_2026-12-09.json
# ...and the frozen-verdict rows (the default --freeze):
python scripts/crosswalk_gate_score.py --page rio_linda_strat
python scripts/crosswalk_gate_score.py --page richmond
# ...the Mapillary-detection reference rows need the per-card probe file (not committed;
# archived on the lab share, sha256 da69dd10...):
python scripts/crosswalk_gate_score.py --page richmond --probe <probe.json>

# Build a gate (GPU; re-run to retry panos it could not fetch) and preview the send:
python scripts/build_crosswalk_gate.py runs/<city>_crosswalk
python send_to_ps.py runs/<city>_crosswalk/results.jsonl --dry-run
```

## Where each number lives

| Number | Source |
|---|---|
| Rio Linda and Richmond precision, labels kept, real crosswalks kept, their intervals | `scripts/crosswalk_gate_score.py` over `docs/figures/crosswalk-send-gate/data/` |
| Jon's verdicts and notes | `data/ratings_rio_linda_strat.csv`, `data/ratings_richmond.csv` |
| Cards, strata, population counts | `data/sample_rio_linda_strat.json` (sha256 `d95cad20…`), `data/sample_richmond.json` (`6b4c15bc…`) |
| Gate verdicts frozen before rating | `data/e1_freeze_rating_pages_2026-12-08.json` (sha256 `0cd9d7f9…`; first committed as `172c2ea` on branch `crosswalk-overnight-2026-12-08`) |
| Shipped gate verdicts on the same 190 cards | `data/shipped_verdicts_rating_pages_2026-12-09.json`, read from the full-city gate files (their sha256s inside; on klone, `repo-gate206/runs/{rio_linda,richmond}_crosswalk/crosswalk_gate.json`) |
| Rio Linda 1,030 and Richmond 19,273 kept city-wide | those gate files' `counts.sendable_keep` |
| Pixels section: card comparisons, byte-identical re-encode, GPU flips | klone `gate206_20261208/` (`cards_compare.json`, `cards_store_compare.json`, `full_vs_frozen.json`, job logs); the re-encode check was run by hand on the 5 changed panos |
| Mapillary-detection reference rows | per-card probe file, not committed; archived on the lab share (sha256 `da69dd10…`) |
| Juneau table, FP classes | `docs/overnight_crosswalk_20261208/RESULTS.md` (E1), `docs/overnight_crosswalk_20261208/e1_score.json`, `scripts/overnight_20261208/e1_score.py` |
| City-wide effect table | `docs/overnight_crosswalk_20261208/day2_city_table.json` (`S0` as sent, `S2` gate), `scripts/overnight_20261208/day2_city_table.py` |
| GSV prospective result (Teaneck, St. Louis) | `docs/crosswalk_gsv_test_20261208/score.json` (from its `score.py`); write-up `RESULTS.md` beside it |
| The rule's parameters | `crosswalk_gate.py` (`SEGMENTER`, `RADIUS`, `NO_PIXELS`); the freeze file's `rule` block |
| Richmond "unsure" card kept | `ratings_richmond.csv` + the freeze file (`e1_keep`) |
| 3070 parity (3 panos, 21 candidates) | this PR's description; `scripts/build_crosswalk_gate.py` on 3 panos of the Rio Linda page |
