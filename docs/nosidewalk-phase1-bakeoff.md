# NoSidewalk Phase 1 bake-off: pre-registration (#220)

**Status: every decision of section 14 is DECIDED (Jon, 2026-12-15). Nothing below has run.**
**J1 to J5 (section 15) were decided by Jon on 2026-12-15, each as recommended. Training may start once the pin amendment (section 11) is written.**
No arm has been trained, no DINO feature extracted, and no arm scored on any view named here. This doc fixes
the arms, data, splits, metrics and decision rule first. Results go below the marker at the end. Revisions
made while nothing has run are dated in the history below. Once the first step of section 11 runs, a changed
rule is a dated amendment, and the number it touches becomes exploratory. Written by Claude Fable 5.2
(`claude-fable-5-2`); the second-review revision finished by Claude Opus 5.5 (`claude-opus-5-5`).
Branch `220-phase1-bakeoff`.

History, all of it before anything ran:

- **2026-12-14:** first draft (fa7b569), then a revision after Claude Opus 5.5 (`claude-opus-5-5`) reviewed
  it (b8d05c1). Every choice that was Jon's was marked provisional.
- **2026-12-15:** Jon decided them, in chat with the coordinating session (sections 13 and 14). Two decisions
  differ from the provisional defaults: no arm trains in Columbus or Seattle (D4), and the 7,824 unsent
  views are labelled now as a reserve that this round does not use (D12). Evansdale IA is not in this round
  (D9).
- **2026-12-15, second review:** Gemini 4 Neon (`gemini-4-neon-high`) reviewed 01b11c6. This revision closes
  the specification gaps it found and changes none of Jon's decisions. Four points it raised are new design
  choices, so they are put to Jon as open items J1 to J4 and are not decided (section 15). Revision by
  Fable 5.2, finished by Opus 5.5, which rechecked the D20 recount and the pool and labels pins.

It replaces the "pre-registered comparison" block of the Phase 1 plan Jon approved on #220 on 2026-12-12
(issue comments of 22:53Z and 23:33Z). Section 14 lists each place where it differs from that plan.

**In brief**

- **Arms.** C: off-the-shelf segmentation, no training (the floor). B: a frozen DINOv3 ViT-L backbone with a
  small trained head, DINOv2-L as the comparison backbone, trained on Sonnet 5.5 teacher labels. A: a
  RampNet-style heatmap detector with a NoSidewalk channel, trained **only if B does not pass**.
- **Training data.** The #220 teacher batch (`docs/ns-teacher-220.md`): 40,000 Sonnet answers on GSV views of
  32 US cities. After the exclusions of section 4: **29,321 train and 3,718 val views, from 30 cities.** No
  arm trains on any view of Columbus, Seattle or Laurens, the three cities with human truth.
- **Primary metric.** Per-view AUC against the sidewalk inventory at the view's own location, on PR 231's
  Columbus test streets: 1,767 views on 360 streets. Sonnet's own AUC on those views is 0.977 [0.967, 0.985].
- **Rule.** B passes if it beats C, is non-inferior to Sonnet (margin -0.03), reaches precision >= 0.90 at a
  tau fixed on dev, and keeps its recall there within 0.10 of Sonnet's. Otherwise A is trained and read by
  the same clauses, unless the DINOv2-L entry passes and Jon adopts it. The three candidates share one error
  budget on the test set (section 8).
- **Held out.** Columbia SC entirely, read once after the freeze. Evansdale IA and the Mapillary cities are
  not in this round.
- **Spend.** The bake-off makes no paid API call. Compute is klone `sbatch`. Labelling the reserve views
  (D12, about $14.50) is a teacher run of its own, outside the bake-off.
- **Open, for Jon, before training** (section 15): a black-frame mask in B's training (J1); the
  false-alarm rate at which clause 4 compares recalls (J2); what a B-v2 pass is worth if A is run after it
  (J3); the labelled views on Teaneck's snow streets (J4).

## 1. Question

Which open-weight per-view model becomes the Phase 1 NoSidewalk model? PR 231 showed that Sonnet 5.5 reads a
single view correctly (Columbus view AUC against per-location truth: 0.978 on PR 231's published 1,974
views, 0.977 on the corrected set used here) and that the loss on partial sides comes from pooling views per
side, not from the views. So the production candidate is a cheap per-view model run on many views, with the
side readout built on top (#233, #234). Sonnet is the teacher and the reference line. It is never an arm and
never in production (#227).

## 2. Conventions

- **Unit:** one perspective view of one street side: 1,024 px, 90 deg FOV, pitch -30 deg, aimed along the
  side's outward normal, JPEG quality 95. These are the views of #203, #209, PR 231 and the teacher batch.
- **Score:** every arm gives a view one score in which **higher means sidewalk present**, like Sonnet's
  `p_present`. NoSidewalk (absent) is the positive class. AUC is P(an absent view scores below a present
  view), ties count one half (`nosidewalk_zeroshot.weighted_auc`). A view is called absent when its score is
  <= tau.
- **Side** means one side of one street (a "face" in #201 to PR 231).

## 3. Arms

| | Model | Trained on | Seeds |
|---|---|---|---|
| **C** | #201's segmentation arm, per view | nothing | none (deterministic) |
| **B** | frozen DINOv3 ViT-L/16 + small head; DINOv2 ViT-L/14 as comparison backbone | Sonnet teacher labels (section 4) | 3 |
| **A** | RampNet-style heatmap detector with a NoSidewalk channel | PS NoSidewalk label points (amendment) | 3 |

**C, the floor.** #201's arm as #209 pinned it, with no tuning. It has two steps, as
`scripts/nosidewalk_zeroshot_klone.sh` runs them. `scripts/footway_segmentation.py segment` (#47's recipe, and
the script the approved plan names for C) labels each view. `scripts/nosidewalk_zeroshot.py bands` (LF sha256
`493bc85c...7607feb`, checked on this branch) turns the label map into a score; the plan gave C no score
(D17). Model: `facebook/mask2former-swin-large-mapillary-vistas-semantic` at revision
`4772b6bf101d91f2534c106dc524d906aeb3c68a`, fp16, in #201's klone environment (torch 2.6.0, transformers
5.15.0; #209 clarification C3 says another version is a different arm). The view's score is its
**walkway share**: Sidewalk + Pedestrian Area + Curb Cut over the observed samples of the 3-15 m ground band.
A view with under 50% of its band unoccluded is unobserved and has no score. No Seattle threshold is reused.
The per-view band histograms of H2 and H3 (section 5) are already committed (`view_bands.jsonl.gz` of #201 and
#209 cover all 2,793 and 1,480 views), so only the Columbus views and the teacher val and test views need a
new segmentation job.

**B, frozen backbone plus head.**

- **Backbones**, frozen, eval mode, bfloat16 autocast: DINOv3 ViT-L/16
  (`facebook/dinov3-vitl16-pretrain-lvd1689m`) is B. DINOv2 ViT-L/14 (`facebook/dinov2-large`) is the
  comparison backbone, **B-v2**, run through the same steps.
- **Input:** the stored 1,024 px JPEG, whole, ImageNet mean and std, no augmentation. DINOv3 at 1,024 px
  (64 x 64 patches); DINOv2 at 1,022 px (73 x 73, bicubic resize). If 1,024 px does not fit the GPUs at hand,
  both drop to 768 px (770 for DINOv2), recorded in the pin amendment (section 11) before any score.
- **Feature per view:** `[CLS ; mean of patch tokens]` with register tokens skipped (2,048-d), plus the
  4 x 4 average-pooled patch grid (16 x 1,024-d), both stored once. The grid is
  `torch.nn.functional.adaptive_avg_pool2d(patches, 4)` on the patch tokens laid out as rows by columns. On
  64 x 64 and 48 x 48 patches that is the mean of each 16 x 16 or 12 x 12 block. DINOv2's 73 x 73 and
  55 x 55 do not divide by 4, and the function's own bins apply, per axis: patches 0-18, 18-36, 36-54 and
  54-72 at 73 (19 each, neighbours sharing one row or column), and 0-13, 13-27, 27-41 and 41-54 at 55.
- **Heads** (the only trained weights; one logit, `p_present` = sigmoid): **H-lin**, linear on the 2,048-d
  feature; **H-mlp**, a 2-layer MLP (hidden 512, GELU, dropout 0.1) on the same; **H-grid**, the same MLP on
  `[CLS ; 4 x 4 grid]`.
- **Target:** Sonnet's `p_present` as a soft label, binary cross-entropy. No class weights, no per-city
  balancing, uniform sampling over training views.
- **Training:** AdamW, batch 256, at most 50 epochs, early stop on teacher-val AUC (patience 5), inputs
  standardised with the training mean and std. Grid: the 3 heads x lr in {1e-3, 1e-4} x weight decay in
  {0, 0.01}, so 12 settings per backbone, 3 seeds each.
- **Selection:** per backbone, the setting whose 3-seed mean score (the score that is deployed) has the
  highest teacher-val AUC; settings within 0.001 go to the simpler head (H-lin, then H-mlp, then H-grid).
  **Selection uses teacher labels on the val split only, never human truth.** Teacher-val also stops each
  seed's training, so the selected setting's val AUC is optimistic and is not reported as an estimate; S1 on
  the test split is. The selected setting and its head weights' sha256 are committed before any human-truth
  score is computed.
- **B's score** for a view is the mean of its 3 seeds' `p_present`. **B is the DINOv3 entry.** B-v2 is
  reported beside it on every metric. It is a second candidate, specified here in full and frozen with B,
  with a smaller share of the error (section 8).
- **Compute:** klone, `sbatch` on `ckpt`. The plan is to reuse the crosswalk track's `validator_ft` job
  scaffolding (RampNet#313) and a DINOv3 setup shared with that track. **That shared setup is not built yet.**

**A, conditional.** A RampNet heatmap detector with a NoSidewalk channel, trained as RampNet#274 trained
`crosswalk_s4`, on klone (about 4 GPUs x 1-2 h per seed, 3 seeds; the estimate is the plan's, not measured).
It is trained only on the trigger of section 8. Fixed now:

- **Its view score:** 1 minus the maximum of the NoSidewalk heatmap over the equirect pixels inside the
  view's frustum (the same 90 deg view at pitch -30 deg along the side's outward normal), on the pano's
  normalized 4,096 x 2,048 image, averaged over the 3 seeds.
- **Truncated store files** (section 10) reach A as they reach the view renderer. The 13,312 x 6,656 file
  is pasted at the top left of a black 16,384 x 8,192 frame, and that frame is resized to 4,096 x 2,048. A
  truncated file is never resized on its own, which would stretch it over the whole sphere. The frame's
  black part (the right 3/16 of the columns and the bottom 3/16 of the rows) is left out of the maximum.
  A is scored on exactly the views the other arms get: a view more than 25% black is in no set. How
  truncated panoramas enter A's training is part of A's amendment.
- **Its exclusions,** for training and validation data alike: every city with a human-truth set of section
  5 (Columbus, Seattle and Laurens; D4, D8) and every held-out city of section 9. D4 covers every trained
  arm, A included: its purpose is that P1 and H2 are tests in cities no arm has trained in. GSV panoramas
  only, and none that is third-party by rule 5 of section 4 (D20). With those three cities out, the
  bench-street and 30 m rules of section 4 have nothing left to remove.
- **Its metrics and rule:** sections 6 to 8, at A's own level (section 8).
- **Not fixed now:** its label set, ignore mask and training config. They go in a dated amendment before A
  trains. That amendment is written after B's and C's results are known. So nothing from a human-truth set
  or a held-out city may shape it, B's and C's per-view and per-slice results on those sets included: A's
  choices are made on A's own validation data. A's stricter level is the price of that timing.

## 4. Training data: the teacher batch, splits and exclusions

Source: `docs/ns-teacher-220.md` and `docs/data/ns_teacher_220/*.json`. 47,824 views were rendered from GSV
panoramas of 32 US Project Sidewalk cities in the lab store; the first 40,000 of a seeded street order were
sent to `claude-sonnet-5-5` (#203's frozen P1, effort low). Answers: 27,639 yes, 12,204 no, 157 `cannot_tell`.
The sent views cover 6,884 streets and 20,024 panoramas.

**Split rule (the teacher batch's, fixed before any answer, unchanged here).** Per street:

    u = int(sha256("ns-teacher-220:<city>:<street_edge_id>").hexdigest()[:8], 16) / 2**32
    split = train if u < 0.80, val if u < 0.90, else test

Every view of a street takes the street's split. `<city>` is part of the key because PS street ids are per
city. A `bench` column marks streets in a human-truth sample (#203's Seattle sample, #209's Laurens study,
PR 231's Columbus sample).

| Sent views | train | val | test | all |
|---|---|---|---|---|
| all | 32,150 | 3,978 | 3,872 | 40,000 |
| in Columbus or Seattle (rule 0) | 2,642 | 250 | 313 | 3,205 |
| on `bench` streets (all in those two cities) | 521 | 41 | 70 | 632 |
| `cannot_tell` | 130 | 11 | 16 | 157 |
| **used here** | **29,321** (20,209 yes / 9,112 no) | **3,718** (2,573 / 1,145) | 3,856 (2,702 / 1,154) | |
| rendered, never sent (the reserve, D12) | 6,435 | 562 | 827 | 7,824 |

Counts are from the local, gitignored `runs/_teacher/main/{views,answers}.csv`, recounted on 2026-12-15
with `ns_teacher`'s own helpers, and agree with the committed aggregates wherever those exist. The used train
views come from 5,037 streets and 14,675 panoramas in 30 cities, the used val views from 638 streets in the
same 30 cities.

**Exclusions from train and val (all DECIDED 2026-12-15, section 14).** The kept set does not depend on the
order of the rules. The counts apply them in the order 0 to 5.

0. **Human-truth cities (D4).** Every view of Columbus and Seattle is dropped from train and val, on every
   street: 2,642 train and 250 val views. P1 and H2 are then tests in cities no arm has trained in, as the
   2026-12-12 decision note asked ("the test cities stay out"). Laurens has no view in the batch. P1's dev
   streets, which set tau, are Columbus streets and go out with the rest.
1. **Bench streets (D1).** Every view on a `bench` street is dropped from train and val. All 562 of them
   (486 Columbus, 76 Seattle) are already out by rule 0, so the rule removes nothing more. It stays as an
   assertion: no kept view is on a bench street (`bench`, per street) or cut from a panorama of a
   human-truth sample (`bench_pano`, which `ns_teacher.py export` writes from `ns_teacher.benchmark_panos`;
   634 sent views, the 2 beyond `bench` both Columbus train).
2. **`cannot_tell` (D13).** No label, so never a target: 133 more views dropped (123 train, 10 val). They are
   not mapped to 0.5 and not a third class.
3. **One panorama, one split, on the rendered pool (D19).** A panorama on two streets whose splits differ
   keeps only the views of its highest-priority split: test, then val, then train; the lower-priority views
   are dropped. The panorama's splits are read from every rendered view, sent or not:
   `ns_teacher.one_pano_one_split_drops(rows, pool=views)`, column `drop_one_pano_one_split_pool` of
   `ns_teacher.py export`. **46 sent train views are dropped, on 23 panoramas,** none of them in Columbus or
   Seattle and none a `cannot_tell` view. 30 of the 46 share a panorama with a sent val or test view (the
   rule on the sent views alone, column `drop_one_pano_one_split`); the other 16 share one with an unsent val
   (6) or test (10) view.
4. **30 m buffer around human-truth panoramas.** A train or val view is dropped when its panorama is within
   30 m of a panorama of a human-truth sample (`ns_teacher.benchmark_panos`: 2,358 in Seattle, 1,477 in
   Columbus, 740 in Laurens). C's ground band reaches 15 m and fusion places ground out to 25 m
   (`geo.DEFAULT_MAX_RANGE_M`), so two panoramas that close on different streets can show the same ground.
   **With rule 0 it removes nothing:** every such panorama is in a city with no train or val view. It stays
   as an assertion in the build, and it still shapes S6's variant list (section 6), where it drops 49 views.
5. **Third-party photospheres (D20).** A GSV panorama is Google's own only when its id is exactly 22
   characters long and does not start with `CIHM0og`. Any other id is third-party: a user-contributed
   photosphere, not Google's car imagery. This is `streetlevel.streetview.is_third_party_panoid` (0.12.10:
   that prefix, or longer than 22 characters), widened to any length but 22. The rule applies to every list
   of every arm: train, val, the teacher test split, the reserve, the human-truth sets and A's panoramas.
   - **What it finds:** 20 sent views (18 Knox, 2 Pittsburgh) on 10 panoramas, all with 64-character ids.
     All 20 are train (17 no, 1 yes, 2 `cannot_tell`), none among rule 3's drops. They are dropped: 18 more
     labelled train views.
   - **What it does not find:** any view in val, in the test split (S1), in the reserve, in P1, H2 or H3,
     or any of the 4,575 human-truth panoramas. So no count and no pin of this section changes.
   - **In the build:** no column flags them. The build applies the test to `pano_id`, prints the count per
     list and asserts 0 outside train.
   - **Why not a length of 64,** as this rule first read: here that is the same 20 views, and elsewhere it
     is too narrow. The 36 city pano lists in the gitignored `runs/_teacher/panos` hold 1,925 third-party
     GSV ids, of 32, 36, 44 and 64 characters, and only 520 of them are 64 long. A draws on such lists.

| Step | train | val |
|---|---|---|
| sent | 32,150 | 3,978 |
| rule 0, Columbus and Seattle | -2,642 | -250 |
| rule 1, bench streets | 0 | 0 |
| rule 2, `cannot_tell` | -123 | -10 |
| rule 3, one panorama one split | -46 | 0 |
| rule 4, 30 m buffer | 0 | 0 |
| rule 5, photospheres | -18 | 0 |
| **kept** | **29,321** | **3,718** |

**Pins.** Each is the sha256 of a list's lines, sorted, one per line (LF, UTF-8, with a final newline). A
line is a view id, except in the labels row. The build must reproduce all of them before training, and the
pin amendment repeats them.

| List | Views | sha256 |
|---|---|---|
| the pool: the 40,000 sent views | 40,000 | `2c22d5b359e5e21970561a17114c8f5df697720404be280e4d9036650f1b7f59` |
| the pool's labels: `view_id,answer,confidence` | 40,000 | `87b51a611d062238522732327fdd58a6f39bf382ec2b2ed27ddac81b1ffe02b2` |
| train | 29,321 | `9403929ff6442229aab7efe1d5db1342e60ce60d9a6158d8fca6283ed580dea0` |
| val | 3,718 | `f96216a71b649b3d68b6f5d7bb6299e7302f5d0aeb487622642481c453cb6a4b` |
| teacher test (S1) | 3,856 | `a25fffb552dbe47f74bf66b0989dfe764d15449d6cee28bb53e812f02d33fe9c` |
| S6's train list (section 6) | 31,387 | `9d6ece5a1548022f63bd3b64328e6078d353f66b8e1ec279e4529c4f9301439d` |

The pool is the 40,000 views of the 122 batches of the teacher run `main`, submitted between
2026-12-15T02:35Z and 04:12Z (`submitted_at` in the gitignored `runs/_teacher/main/batches.json`; `batch_id`
in `answers.csv`). The reserve is labelled as a run of its own (D12, below), so
`runs/_teacher/main/answers.csv` stays these 40,000 rows, and it is the only answers file the bake-off
opens. The build asserts its row count, the pool pin and the labels pin. The labels pin covers what the
heads learn from: in the pin's lines `confidence` is written as an integer (`88`; the file holds `88.0`,
and every value is whole), and `p_present` is confidence / 100 for a yes and
1 minus that for a no (checked on all 39,843 labelled rows).

**Test split.** All 3,856 sent test views with a yes or no are the teacher-agreement set (S1, section 6), the
70 on bench streets included. 312 of them are in Columbus or Seattle, cities no arm trains in, and S1 reports
those apart.

**The 7,824 rendered, never-sent views: a reserve (D12).** Jon's decision of 2026-12-15 is to label them
now (about $14.50 at the measured $0.00185 per view), as a reserve for a later, separately registered
round. **This bake-off does not use them:** not for training, val, test, tau or
any metric, not as pseudo-labels, and it does not read their answers. They are the tail of the seeded street
order (1,353 streets; train 6,435, val 562, test 827; 730 of them in Columbus or Seattle), so leaving them
out does not bias the sent sets. They keep their splits. Rule 3 already accounts for them: it is applied on
the rendered pool (D19), so the 16 sent train views that share a panorama with a reserve val or test view
are already out of this round's train list.

**The reserve is a separate run with its own answers file.** `ns_teacher.py export` rewrites a run's
`answers.csv` from every answer the run holds, so labelling the reserve inside `main` would have turned the
pool's file into 47,824 rows. The coordinating session labels it as the run `reserve` instead
(`runs/_teacher/reserve`, gitignored). Its `views.csv` holds exactly the 7,824 views, none of them in the
pool, and its first batches went out on 2026-12-15 at 14:22Z. `runs/_teacher/main` is not written again.
Checked on 2026-12-15 while reserve batches were out: `main/answers.csv` still had the sha256 that the
coordinating session recorded before it submitted the reserve (`0aa895a7...edcfcc6`, in
`runs/_teacher/reserve_pre_sha256.txt`). No bake-off script takes a path under `runs/_teacher/reserve`.

**The 157 `cannot_tell` answers.** 83 are in Teaneck NJ (4.8% of its 1,718 sent views; no other city reaches
1.3%), on 69 panoramas and 36 streets, all from full-size 16,384 x 8,192 store files. **The cause in Teaneck
is snow.** The coordinating session looked at 16 of the 83 views on 2026-12-15 and reports snow in 15 of
them. Teaneck has no human truth in this bake-off, so the look could not see one. This author opened no
image. Sonnet's answers fit the report, and they show its doubt on the whole of those 36 streets, not only
on the 83 views:

| Teaneck, sent views | labelled yes or no | answered no | median confidence |
|---|---|---|---|
| on the 69 panoramas with a `cannot_tell` view | 55 | 36 (65%) | 72 |
| on other panoramas of the same 36 streets | 78 | 46 (59%) | 80 |
| on Teaneck's other 253 streets | 1,502 | 398 (26%) | 96 |

So 133 labelled Teaneck views (110 train, 13 val, 10 test) are on those streets, and their 82 "no" answers
are doubtful if snow is the reason. Handling:

- train and val: the 157 are dropped (rule 2). Teaneck stays in training (D13): 1,254 of its views are in
  the train list and 227 in the val list. Whether the 133 stay as well is J4 (section 15). Until Jon
  answers, they stay, as D13 reads.
- test: the 16 are outside S1, because the teacher gave no label. Each arm's scores on them are reported:
  the median and quartiles, and the share at or below the arm's tau (section 8), which is the only
  operating point an arm has. An arm without one reports the median and quartiles only.
- human-truth sets: every arm scores every view. Sonnet is unobserved where it answered `cannot_tell` (1 of
  the 1,767 primary views), so comparisons with Sonnet are on the views it answered.
- Earlier versions allowed a truth-blind look at the Teaneck views before training, with any rule that
  followed to be an amendment. The look above is that look. This revision derives no rule from it, and the
  pins of this section stand. If Jon chooses a rule under J4, the train and val lists are re-pinned in a
  dated revision before any training.

## 5. Human-truth sets (exact files)

Human truth is never a training target and never used for head or hyper-parameter selection. No arm trains
on any view of the three cities below (section 4, rule 0; Laurens is not in the batch).

| Set | Files | Test size | Sonnet on the same views |
|---|---|---|---|
| **P1, Columbus OH, truth per location (primary)** | below | **1,767 views** (832 absent, 935 present), 360 streets | view AUC **0.977** [0.967, 0.985], n 1,766 |
| H2, Seattle WA, truth per side (secondary) | below | 2,367 views (1,173 on absent sides, 1,194 on present), 509 sides, 427 streets | view 0.947 [0.934, 0.959]; side q75 0.989 [0.981, 0.995] |
| H3, Laurens IA, GSV views, truth per side (descriptive; DECIDED 2026-12-15, D8) | below | 706 views, 144 sides (60 full, 37 partial, 47 present) | view 0.899 [0.865, 0.930]; side q75 0.906 [0.859, 0.947] |

**P1, Columbus.** All paths under `docs/overnight/data/nosidewalk_claude_rural/columbus/` (PR 231, commit
48bf12f, in this branch's history).

- **Views:** `views_columbus.csv` (2,980 rows: `view_id`, `sha256`, `local_truth`), geometry and hits in
  `views_spec_columbus.csv`. **Corrected set (#239):** the 632 views cut from truncated store files are
  replaced by the 332 re-renders of `ns_teacher.py --run fix` and 300 are dropped, leaving 2,680 views.
- **Truth:** `local_truth`, PR 231's per-view rule: #221's join to the Central Ohio sidewalk inventory at the
  panorama's foot and 5 m either way along the street; at least 2 hits that all agree. `mixed` (83 test
  views) and `nohit` (6) are left out. Worn path counts as absent (#220 decision).
- **Split, strata, tiers:** `faces_columbus.csv` (`split`, `stratum`, `tier`). **Test = PR 231's 360 test
  streets:** 1,856 views, 1,767 with a local truth. **Dev = its 156 dev streets:** 824 views, 766 with a local
  truth (376 absent, 390 present), used only for tau (section 8).
- **Sonnet:** `answers_sonnet_p1_columbus.csv` with the fix run's answers swapped in; the aggregate is
  `docs/data/ns_teacher_220/columbus_fix_metrics.json`, `new.view_local`.
- **TODO before any arm is scored:** commit the corrected set's manifest (view id, sha256, source kind) under
  `docs/data/ns_bakeoff_220/`. The re-renders' list is so far only in the gitignored
  `runs/_teacher/columbus_fix/views.csv`. Columbus is a public deployment, as PR 231's committed files are.

Why this truth is the primary one: the inventory is a human-made record per location. It is not field
verified and carries no per-feature date. Jon's blind review of 98 stretches (#234 amendment B1, rated on PR
236's sheet) supports it over the side-level majority truth. On sides that the majority truth calls present,
the Sonnet readout had reported a gap on 48 stretches, which #234 found lie where the inventory marks absent;
Jon rated 47 of the 47 he could decide as missing. The controls read 20 of 20 missing and 0 of 20. The 98
cards are **not** an evaluation set here: they were chosen with Sonnet's answers, so any comparison on them
favours the teacher.

**H2, Seattle.** Sample and truth: `docs/overnight/data/nosidewalk_zeroshot/face_sample.csv` (`truth2`, SDOT,
per side; a partly paved side counts as present). Views: the 2,793 rows of `views_gsv.csv` that #203 used
(dev 426, test 2,367), checked by sha256 against `input_manifest.json.gz`. Sonnet's answers:
`docs/overnight/data/nosidewalk_claude/answers_sonnet_p1_test.csv`.

**H3, Laurens.** Views: `docs/data/nosidewalk_laurens/views_gsv.csv` has 1,482 rows. 1,480 have a Sonnet
answer in PR 231's `answers_sonnet_p1_laurens_full.csv`; the other 2 are one panorama on street 22. **H3 is
the 706 answered rows on the 144 scored test sides.** Truth, tiers and split: PR 231's `face_scores_full.csv`
(`truth2` with the gravel relabel). Laurens is not in the teacher batch. Its Mapillary views are not scored
(section 9).

The dev splits of H2 and H3 are not used.

## 6. Metrics

**Primary.** Per-view AUC on P1 (test), **unweighted** (every view counts 1, as PR 231's view-local AUC), for
C, B, B-v2 and Sonnet, each with a 95% CI, and the paired differences **B - C** and **B - Sonnet** (and
B - B-v2, B-v2 - C, B-v2 - Sonnet), each on the views both score. Each arm's coverage of the 1,767 views is
reported; B is also reported on all of them. PR 231 sampled every eligible D, W and M street but 145 of 275 A
and 145 of 759 P streets, so the unweighted number describes this sample, not Columbus. S3 gives the
weighted estimate.

**At the operating point** (tau from dev, section 8), on P1 test: precision and recall of `absent` and the
false-alarm rate on present views, with CIs, for every arm and for Sonnet at its own tau from the same dev
rule. Sonnet is also shown at its frozen 0.28 (PR 230), which no rule here depends on unless Sonnet has no
operating point (section 8). Each arm's recall at a test false-alarm rate of exactly 2% is reported beside
these: the ROC's vertices are the arm's distinct score values, starting from (0, 0), and it is linear between
two vertices. That number removes the dev-to-test noise in tau. It enters no rule as the doc stands; J2
(section 15) asks Jon whether clause 4 should read it.

**Secondary.** None of these enters the rule.

- **S1, agreement with the teacher, test split** (3,856 views, 668 streets, 30 cities; 2 of the 32 have no
  sent test view): AUC of the arm's score against Sonnet's yes/no; share of identical calls and Cohen's kappa
  at the threshold that maximises agreement on val; AUC per city (descriptive: 2 cities have at most 2 test
  streets). It is reported in two parts. The 28 training cities (3,544 views, 612 streets) give an in-city
  number, since train and test streets of one city can adjoin. Columbus and Seattle (312 views, 56 streets)
  are cities no arm trains in.
- **S2, side level on Columbus test, as PR 231 and #234.**
  - Lowest view score per side (#234's arm M; sides with at least 1 scored view: 247 full, 66 partial, 279
    present_clean, 81 present_mixed): AUC partial vs present_clean (the side-level headline), full vs
    present_clean, partial vs all present, all absent vs all present.
  - q75 per side (PR 231; at least 2 scored views: 645 sides): AUC on all sides, full vs present, partial vs
    present.
  - Paired differences to C and to Sonnet. Sonnet on the corrected set: lowest view 0.940 / 0.985 / 0.873 /
    0.927 (point estimates); q75 0.941 [0.918, 0.960], 0.970, 0.831.
- **S3, P1 slices** (descriptive): inside partial and present_mixed sides, inside full and present_clean
  sides; residential, arterials; full-size and padded views (section 10); weighted to all eligible Columbus
  streets (PR 231's stratum weights).
- **S4, Seattle (H2):** view AUC against the side's truth (unweighted); side AUC by q75 (population-weighted,
  as #201 and PR 230) and by lowest view. Also, for every arm and for Sonnet: the share of views called
  absent at the arm's Columbus tau, on absent sides and on present sides. tau is set in Columbus (section
  8), and this is the one look at whether it carries to another city. It is descriptive only: the truth
  here is per side, so a view on a partly paved present side can rightly be called absent.
- **S5, Laurens GSV (H3):** view and side AUC; full vs present and partial vs present.
- **S6, the two cities put back.** B has seen no Columbus or Seattle view (D4). This variant retrains B's
  selected setting on B's train list plus the 2,066 views of those cities that the provisional draft would
  have trained on (806 Columbus, 1,260 Seattle): train split, non-bench streets, a yes or no, rules 3 to 5
  applied. That is where the 30 m buffer still removes views (37 Columbus, 12 Seattle). 31,387 views in all;
  the val list is B's and only stops training. Read on P1 and H2 beside B, its paired difference to B is
  what teacher labels from the test city itself add. It replaces the first draft's city-left-out variant.
- **S7, learning curve.** B's selected setting on 10, 25, 50 and 100% of the training streets (nested,
  `random.Random(20261214)` over sorted `(city, street_edge_id)`): teacher-val AUC and P1 AUC.
- **S8, hard labels.** B's selected setting trained on yes/no instead of the soft label.
- **S6 to S8 are variant heads, never candidates.** Each is trained once with B's selected setting and
  seeds, with no selection of its own, after B's freeze and before any human-truth score exists. Their
  weights' sha256 are committed with B's, and they are read in the same scoring run as B (run rule 3).
- **S9, cost and licences.** GPU-hours, views per second, and the licence of each model as found (recorded,
  not judged: licensing is deferred, #220 decision of 2026-12-12).

**Not in this round:** the `side_intervals` readout per arm (PR 233, #234). The approved plan listed it. At
the bench's 2-3 views per side, #234 found 68% of Columbus test sides `unobserved`, and the readout's code
is not on this branch. It moves to the dense-view step (D11).

## 7. Seeds and intervals

- **Seeds:** every trained head, and A, uses seeds 0, 1 and 2 (torch, numpy, Python, data order). An arm's
  score is the mean over its seeds. Per-seed P1 AUCs and their range are reported. C has no seed.
- **Intervals:** street-cluster bootstrap, seed 20261127 (`nosidewalk_zeroshot.bootstrap`, as PR 230 and
  PR 231), percentile intervals. All views of a street are resampled together. Reported intervals are central
  95% from 2,000 replicates. The intervals of clauses 1 and 2 are at each candidate's level (section 8), from
  10,000 replicates; `nosidewalk_zeroshot.ci` is fixed at 95%, so the scoring script takes those percentiles
  itself.
  - Columbus: streets within PR 231's strata (D / W / M / A / P).
  - Seattle: #201's strata. Laurens: #209's street patterns, as PR 231.
  - Teacher test split: streets over the whole split, not within city.
- **Cluster key:** a street is the pair (city, street id) everywhere, because PS street ids are per city.
  `nosidewalk_zeroshot.bootstrap` groups rows by the bare `street_edge_id` field. That is right for one city
  at a time and wrong for S1: the teacher test split's 668 streets would collapse into 639 clusters. So the
  scoring script writes the pair into that field before it calls the function, for every set.
  - **The pair is the tuple `(city, int(street_edge_id))`, never a string.** The function draws streets by
    their position in the sorted key list, and the reference runs keyed their rows by the integer id. A
    tuple sorts within one city as those integers do, so every resample is the reference's. A string does
    not (`columbus-oh:100` sorts before `columbus-oh:12`), and the intervals of the reproduction gate
    below would then differ in their last digits. Checked on synthetic rows: the tuple key returns the
    integer key's interval exactly, the string key does not.
  - Rows are passed in the reference run's order, because the function visits strata in the order they
    first appear.
- **Paired differences** compute every arm on the same resampled streets.
- The bootstrap does not include seed variance; the per-seed range shows it.
- **Three candidates, one error budget.** B, B-v2 and A can each be read on P1 test, so section 8 divides
  the one-sided 2.5% of clauses 1 and 2 among them in advance. Everything else is secondary or descriptive
  and carries no correction.
- **Reproduction gate.** Before any arm's human-truth score is computed, the scoring code must reproduce
  Sonnet's P1 number (0.9773 [0.9672, 0.9854], n 1,766) and PR 231's Seattle view AUC (0.947 [0.934, 0.959]).

## 8. Decision rule

**Operating point.** For each arm, and for Sonnet, tau is fixed on P1 dev:

- **Candidate values:** the distinct scores the arm gives the dev views that have a local truth (766 when
  it scores all of them: 376 absent, 390 present). The 58 dev views without one (`mixed`, `nohit`) supply
  no candidate.
- **False-alarm rate of a candidate t:** the share of the dev present views the arm scores whose score is
  at or below t (out of 390 when all are scored).
- **tau** is the largest candidate whose false-alarm rate is at most 2% (at most 7 of 390). A candidate
  below every present view's score qualifies, at a rate of 0. Of the thresholds that keep the dev
  false-alarm rate within 2%, this is the one that calls the most dev views absent.
- **No operating point:** only when even the lowest candidate is above 2%. That takes more than 2% of the
  dev present views (8 of 390) tied at the arm's lowest score.

This is the matched false-alarm point #220 asks for. P1 dev is used for tau only. B's setting is frozen
before any dev score exists. tau is a noisy number. It rests on the 7 or 8 lowest-scoring of 390 present
views, so the true false-alarm rate at it has a standard deviation of about 0.7 points around 1.8% (a
calculation from the order statistic, not a measurement), before any drift between dev and test streets.

- **A candidate with no operating point FAILS** (outcomes, below): clauses 3 and 4 cannot hold for it, and
  no interval exists to say otherwise.
- **C can end up without one,** since a walkway share can be exactly 0 on many views. It is then reported
  as such, with its false-alarm rate and recall at score 0 on dev and on test. Clause 1 needs only C's AUC
  and is not affected.
- **If Sonnet has none,** clause 4 is read against Sonnet at its frozen 0.28 (PR 230). That would take 8
  dev present views at Sonnet's single lowest score. It is written down so that the rule covers every case.
- **tau is a Columbus number:** the dev streets are Columbus streets (D6). Clauses 1 and 2 compare AUCs and
  need no threshold, so they are the tests in a city no arm has trained in. Clauses 3 and 4 are read at a
  threshold set in the test city. Whether tau carries to another city is not tested; S4 gives the one
  descriptive look.

**Candidates and their share of the error (DECIDED 2026-12-15, D16).** Up to three candidates are read on the same
P1 test views. Clauses 1 and 2 are one-sided tests, and the 2.5% that a 95% interval gives one candidate is
divided among the three in advance:

| Candidate | Read | One-sided level | Interval for clauses 1 and 2 |
|---|---|---|---|
| B (DINOv3) | first scoring run | 1.5% | central 97% |
| B-v2 (DINOv2-L) | the same run, same frozen pipeline | 0.5% | central 99% |
| A | only on the trigger below | 0.5% | central 99% |

The levels sum to 2.5%. So for clause 1, and likewise for clause 2, the chance that any candidate passes it
without truly meeting it is at most 2.5%, whatever the correlation between the three (union bound). B-v2 is
specified in full here and frozen before the read; only its level is stricter. The bound assumes each
candidate is fixed without sight of the test results. A's design is not (section 3); its own rule (no
human-truth result may shape it) and its stricter level stand in for that.

A fresh test set for A would be cleaner, and none exists: PR 231 sampled every eligible D, W and M street,
so a new Columbus draw could hold only A and P streets. Splitting P1 test into two halves, one held back for
a later candidate, was considered and not chosen (D16; specified in b8d05c1). It removes reuse outright and
costs the power in the last row of the table below.

**Clauses,** read once on P1 test, for candidate X:

1. **Beats the floor:** the paired AUC(X) - AUC(C) interval at X's level has a lower bound above 0.
2. **Non-inferior to the teacher:** the paired AUC(X) - AUC(Sonnet) interval at X's level has a lower bound
   above -0.03.
3. **Precise at its operating point:** precision of `absent` at X's tau is >= 0.90 (point estimate; 95% CI
   shown, with the false-alarm rate). This is the approved plan's bar, and on this sample it is weak. P1 test
   has 832 absent and 935 present views, so at a 2% test false-alarm rate precision is 832R / (832R + 18.7),
   which is above 0.90 for any recall R above about 0.20 (about 0.41 at 4%). It catches only a tau that does not
   transfer from dev to test. If X's tau calls no test view absent, precision is 0/0 and the clause does
   not hold.
4. **Recall at the matched false-alarm point (new; DECIDED 2026-12-15, D6):** recall of `absent` at X's tau is no
   more than 0.10 below Sonnet's recall at Sonnet's tau, on the views both score (point estimates; paired 95%
   CI and both test false-alarm rates shown). For scale: at its frozen 0.28 Sonnet has recall 0.884 at a test
   false-alarm rate of 2.4% (22 of 935). The two taus need not give the same test false-alarm rate. Whether
   the clause should compare the recalls at one test false-alarm rate instead is J2 (section 15). Until Jon
   answers, the clause is as written here.

Clauses 3 and 4 are bars on point estimates, as the approved plan wrote clause 3. The asymmetry with clauses
1 and 2 is intended: a candidate passes them on the point estimate and FAILS them only when the whole 95% CI
is on the wrong side. Clause 3's interval uses the bootstrap replicates in which X calls at least one view
absent; the number of replicates left out is reported.

**Outcomes for a candidate**

- **PASSES:** all four clauses hold.
- **FAILS:** any one of these.
  - Clause 1's interval has an upper bound below 0, or clause 2's an upper bound below -0.03 (both at its
    level).
  - Clause 3's 95% CI upper bound is below 0.90, or clause 4's paired 95% CI upper bound is below -0.10.
  - It has no operating point.
  - Its tau calls no P1 test view absent (precision 0/0, recall 0).
- **INCONCLUSIVE:** otherwise.

**What follows**

- **B passes:** B is the Phase 1 per-view model. Its backbone revision, head weights and tau are frozen and
  committed. A is not trained in this round. The held-out reads of section 9 follow. If B-v2 passes too, the
  report says so; preferring it to B (on licence grounds, say) is Jon's choice and needs no new read.
- **B does not pass and B-v2 passes** (at its 99% level): Jon chooses between adopting B-v2 and running A
  (D14). If he runs A, this doc does not yet say what B-v2's pass is then worth: J3 (section 15).
- **Neither passes** (FAIL or INCONCLUSIVE): A is trained. Jon is told first: A needs a RampNet PR and the
  crosswalk track's training setup. A is read by the same clauses at its level, against the same C and
  Sonnet scores. If A passes, A is adopted. If nothing passes, nothing is adopted, C is not adopted by
  default, and the report goes to Jon (the approved plan reconsiders open-weight VLM students only then).

**Power (estimates, not data).** Sonnet's SE on P1 test is 0.0046, from its CI. With an assumed SE of 0.0065
for a candidate and a correlation of 0 to 0.5 between the two arms' errors, the paired SE is 0.0058 to
0.0080. Chance that clause 2 holds:

| True AUC(X) - AUC(Sonnet) | 0 | -0.01 | -0.02 |
|---|---|---|---|
| **B**, 360 streets, one-sided 1.5% | 0.94 to 1.00 | 0.63 to 0.90 | 0.18 to 0.33 |
| **B-v2 or A**, 360 streets, one-sided 0.5% | 0.88 to 1.00 | 0.47 to 0.81 | 0.09 to 0.20 |
| for comparison: one candidate alone, 360 streets, 95% (the first draft) | 0.96 to 1.00 | 0.71 to 0.93 | 0.24 to 0.41 |
| for comparison: any candidate on half the streets, 95% (the split, not chosen) | 0.76 to 0.96 | 0.42 to 0.68 | 0.14 to 0.23 |

To pass clause 2, B's observed AUC must be within about 0.013 to 0.017 of Sonnet's, so roughly 0.96 or
higher. A B that is truly 0.02 below Sonnet meets the margin and will still usually read INCONCLUSIVE, and A
is then trained. Clause 1's power depends on C's per-view AUC on P1, which is not known. Clause 4 has no
power estimate. The margin is wide next to the teacher's own error: a candidate exactly 0.03 below Sonnet
has a ranking error (1 - AUC) of 0.053, against Sonnet's 0.023.

D4 does not move this table: it depends on the test set and on the true difference, not on the training set.
D4 can move the true difference. B now trains on 29,321 views and none from Columbus, where the provisional
draft had 31,387 with 806 from Columbus. S6 measures what that costs.

**What counts as Sonnet's ceiling.** Sonnet's own per-view AUC on P1 test, on the same views and truth:
**0.977 [0.967, 0.985]** (n 1,766; precision 0.971 and recall 0.884 at 0.28). It is recomputed on every
bootstrap resample for clause 2. It is a reference line, not a bound: B learns Sonnet's labels, not the
inventory, and may land on either side. "At the ceiling" means clause 2 holds. "Above the teacher" is
claimed only if the paired CI lower bound is > 0. For S1 the ceiling is Sonnet's agreement with itself: 550
sent teacher views are the same (panorama, street, side) as a PR 231 Columbus view, so Sonnet answered them
twice; the retest is read on the 482 whose store file has the recorded size (the other 68 were mis-framed in
PR 231). It has not been computed.
Sonnet's side-level numbers are not a ceiling for a per-view model: they include the pooling loss.

**Flags,** reported with the verdict without changing it: B below C on H2 or H3 with the paired CI wholly
below 0; B more than 0.03 below Sonnet on H2 or H3 with the paired CI wholly below -0.03; a per-seed P1
range above 0.01; an arm scoring under 95% of P1 views; padded views more than 0.03 AUC below full-size
ones; a P1 test false-alarm rate above 4% at an arm's tau.

## 9. Held-out cities and scope

- **Columbia SC: held out entirely.** `ns_teacher.py` excludes it by code and the teacher batch has no
  Columbia view. No Columbia view is rendered, labelled, embedded or scored, and none of its labels is read,
  for any arm including A, until the winner (arm, weights, tau) is frozen and committed. Then it is read
  **once** and reported whatever it says. It does not change the adoption. Its truth unit, views and metric
  are not defined here; they are registered in a dated amendment before any Columbia data is opened.
- **Evansdale IA: not in this round (D9).** It is in no training set: the teacher batch has no Evansdale
  view, and none has been rendered or labelled. Nothing here reads it.
- **Massachusetts pilot (Worcester, Cambridge): held out, as the approved plan held Worcester out (D18).**
  No pilot view is in any training set: `ns_teacher.py` excludes `worcester*` by code, and Cambridge is not
  among the batch's cities. The plan scores the pilot once at the end, "when it lands". It has not landed:
  the pilot's work is an unmerged branch (`220-massachusetts-pilot`) with a Cambridge pano list, and no
  NoSidewalk truth, views or metric are registered for it. So no pilot read is defined here. If it lands
  before the freeze, it is read once after the freeze under its own dated amendment, like Columbia. Waltham
  MA is a Project Sidewalk deployment, not a pilot town, and is in the teacher batch (1,764 sent views).
- **Rio Linda CA** (#202, read once) is not part of this round and is never trained on.
- **Mapillary cities: out of scope this round.** Laurens IA, Juneau AK and Richmond VA are served from
  Mapillary; the teacher batch holds no view of them. No Mapillary view is trained on or scored here,
  #209's 1,526 Laurens Mapillary views included. The only Laurens imagery used is #209's GSV views (H3).
  The approved plan listed Laurens as a training and dev city; here it gives no training view (D8).
- **Excluded from every training pool:** Taiwan deployments and Zurich / Infra3D imagery (#220 decisions of
  2026-12-12), and every non-US city (the teacher batch's own rule).

## 10. Truncated store files (#238, #239)

Some lab-store files are 13,312 x 6,656 for a panorama recorded as 16,384 x 8,192: the top-left 26 x 13 of 32
x 16 tiles. PR 231's renderer read such a file as a whole sphere, so 632 of its 2,980 Columbus views (312 of
1,477 panoramas) were mis-aimed and about 22 deg too high.

- **Part 1 of the teacher task showed no effect on Sonnet.** 332 views were re-rendered and re-asked; 300
  were skipped as more than 25% black. On the same view set, old vs corrected: view AUC against local truth
  0.976 vs 0.977, side AUC 0.940 vs 0.941, every difference at most 0.006 and inside the CIs. No PR 231 or
  #234 conclusion changes (`docs/ns-teacher-220.md`, Part 1 results).
- **What the bake-off does:** P1 is the corrected set. Truncated files are padded into a black frame, never
  read as a sphere, and a padded view over 25% black is skipped.
- **Padded views are nearly absent from training and common in P1.** 164 sent teacher views are padded (149
  Columbus, 15 Pittsburgh). With Columbus out (D4), the train list holds 12 and the val list 2. In P1, 205
  of the 1,767 test views (11.6%) and 75 of the 766 dev views are padded, each at least 14% black. So the
  trained arms meet the black frame almost only at test time, and "no effect" was shown for Sonnet only. S3
  reads P1 on full-size and on padded views for every arm. That separates the two only after the fact: a
  black-frame effect and an unseen-city effect both land in the primary AUC. J1 (section 15) asks Jon
  whether B's training should see the frame.
- **What the black part is.** In 201 of the 205 padded test views and 73 of the 75 dev ones it is one
  strip, 14.0% of the view: everything more than 56.25 deg below the horizon, which is the ground within
  about 1.7 m of the camera's foot (at a 2.5 m camera). The other 6 views also reach the file's missing
  right edge (up to 19.5% black).
- #238 (the store itself) stays open.

## 11. Run rules

1. This doc is reviewed, then pushed, before any step below.
2. **Pin amendment** (dated, before any val, test or human-truth feature or score exists). Marked TODO until
   then: the scoring script and `docs/data/ns_bakeoff_220/` do not exist yet. It records:
   - the exact checkpoint revisions (DINOv3's checked against the Hub, DINOv2-L's pinned) and the resolution
     used;
   - B's environment (torch, transformers, CUDA, GPU model) and C's;
   - B's determinism settings: how torch, numpy, Python and the data loader are seeded, `cudnn.benchmark`
     off, and whether `torch.use_deterministic_algorithms` is on. If it cannot be on, the amendment says
     so. The spread of one seed run twice is then measured at B's freeze, not here: a head cannot be
     trained without val scores (early stopping), and this amendment comes before any of them. Seed 0 of
     the selected setting is trained a second time, and the two runs' teacher-val AUCs and their largest
     per-view score difference on val are recorded with the freeze. The second run is then discarded; the
     frozen weights are the first run's;
   - the script names and LF sha256: C's two scripts, B's, and the scoring script;
   - the final train and val view lists' counts and sha256, which must equal section 4's pins (the labels
     pin included), and the P1 manifest.
3. Order: C's segmentation job (it produces scores, and no metric is computed yet); B's and B-v2's features,
   heads, selection and freeze; the variant heads of S6 to S8; tau on P1 dev for C, B, B-v2 and Sonnet; then
   every test set, **read once per arm**, with C, B, B-v2 and the variants in the same scoring run. No arm is
   retrained after one of its test numbers is seen. Anything run afterwards is labelled exploratory.
4. A only on the trigger of section 8, with its own amendment first.
5. The held-out reads of section 9 come last.
6. GPU work goes through `sbatch` on klone, never a login node, and nothing runs on Tillicum. The bake-off
   makes no paid API call; labelling the reserve (D12) is a teacher run of its own (`reserve`).
7. Imagery, per-view rows and features of private deployments stay out of the repo. The repo gets code,
   aggregates and this doc. Staged copies on klone sit in a directory with no world access.

## 12. Seen before this registration

- Sonnet's answers and every Sonnet metric quoted here (PR 230, PR 231, #234, `ns-teacher-220.md`).
- C's side-level results on Seattle (#201: AUC 0.947) and Laurens (#209: GSV test AUC 0.853 [0.792, 0.908];
  #216, not on this branch, re-pooled the same Laurens scores with low-tail rules). As far as this branch's
  docs show, C has not been run on Columbus or on teacher views, and no per-view AUC of C has been reported,
  though its per-view scores for H2 and H3 sit in committed files.
- Jon's B1 stretch ratings, in aggregate.
- The counts in sections 4, 5 and 10, made from CSVs. No image was opened.
- Counted in the revision of 2026-12-14 and not used: the two halves of P1 test that the split design would
  have made (streets, views, truth, padding, tiers; b8d05c1). No score, Sonnet's included, was read on
  either half.
- Recounted on 2026-12-15 for Jon's decisions: the train, val and S6 lists of section 4, from the same CSVs
  with `ns_teacher`'s helpers. No image was opened and no score was computed.
- Counted on 2026-12-15 for the second review (section 15), from the same CSVs and the gitignored pano
  lists: pano id lengths on every list; Teaneck's answers by street; the confidence values of Sonnet's
  answers in the pool; the black share of padded views; the reserve run's files. This author opened no
  image, and no score of any arm exists. Sonnet's P1 dev scores were not read to try a tau.
- Opened by the coordinating session on 2026-12-15: 16 of Teaneck's `cannot_tell` views (section 4).
- Not in existence: any DINO feature of a NoSidewalk view, any head, any A config.

## 13. Not verified

- **The arms as stated** (C, then B, then A only if B does not pass; B on Sonnet teacher labels). The
  coordinating session reports that Jon approved this in chat on 2026-12-14. This author did not see that
  chat. The coordinating session recorded it on #220 on 2026-12-14, replacing the 2026-12-12 plan in which
  A and B both ran:
  https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220#issuecomment-7724310646
- **Jon's decisions of 2026-12-15** (section 14) reached this author through the coordinating session, from
  its chat with Jon. This author did not see that chat either. The coordinating session recorded them on
  #220 on 2026-12-15:
  https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220#issuecomment-7737772475
- **D4 and arm A:** that D4 covers A is stated as decided on the coordinating session's word of 2026-12-15:
  Jon's intent is that the test cities are unseen by every trained arm. The record on #220 gives that
  purpose ("unseen-city tests") and does not name A.
- **The reserve run** (D12) was read as a file list, a view list and batch records while its batches were
  out (15 batches, 4,946 views submitted when read; none collected). That every reserve view is labelled
  there, and that `runs/_teacher/main` is never written again, are the coordinating session's to keep.
- **Gemini's review** (section 15): its six findings and its follow-up answer were read in full. The saved
  `reasoning` field of the review is cut short by the wrapper that saved it (4,119 characters kept, 43,421
  bytes dropped), so reasoning beyond that was not seen.
- **J1's mask and J2's reading** are proposals. Nothing was run to test either.
- **"Nothing has run"** was checked on this branch only: it holds no bake-off script, feature or data
  directory. klone was not looked at.
- **The power figures of section 8** are estimates from Sonnet's CI and assumed values for a candidate (SE
  0.0065, correlation 0 to 0.5). Nothing was measured. Clause 4's 0.10 is a judgment.
- **`footway_segmentation.py`:** whether #209 pinned its sha256 was not checked; the pin amendment records it.
- **The Massachusetts pilot's branch** was read only at the head of its doc.
- **DINOv3 checkpoint:** the model id, and a snapshot `ea8dc2863c51...`, were read from a local scratch copy of
  the crosswalk track's `validator_ft/model_defs.py`. Neither was checked against the Hub or klone. The
  DINOv2-L revision is not pinned.
- **The shared DINOv3 setup** is not built; what B reuses from `validator_ft` is settled in the pin amendment.
- **GPU memory and time** for 1,024 px extraction: not measured. **A's cost:** the plan's estimate.
- **C's klone environment** (transformers 5.15.0): not checked to still exist.
- **Licences:** none checked here.
- **Columbia SC:** whether the lab store holds its panoramas, and what its labels look like, were not looked
  at (the store list used for the teacher plan has no Columbia row).
- **Teaneck's snow:** reported by the coordinating session from 16 views; this author opened none. That
  the labelled views of those streets were taken under snow too is inferred from Sonnet's answers, not
  seen.
- **H3's size:** 706 answered GSV views lie on the 144 scored test sides; PR 231 reports 705 scored. Why 2
  rows of `views_gsv.csv` have no Sonnet answer was not looked into.
- **B1's per-card key and Jon's export** are outside the repo (a session scratch directory, pinned by sha256
  in `docs/data/ns_stretch_220/score.json` on branch `220-ns-review-sheet-impl`). That file and
  `docs/nosidewalk-side-intervals-eval.md` are not in this branch's history.
- **The 12 settings of B's grid** are a default chosen here, not a tuned or tested choice.

## 14. Decisions: all DECIDED by Jon, 2026-12-15

Jon decided every item below on 2026-12-15, in chat with the coordinating session, which recorded them on
#220 the same day (section 13). D2 and D3 were approved the day before and are recorded there too. **Two
decisions differ from the provisional defaults of the reviewed draft: D4 and D12.** D9 settles its open
question as no. The second review (section 15) changed none of them. Where a row now points to J1 to J4,
that part is open and the decision itself is as Jon made it.

**Differences from the plan approved on 2026-12-12:**

- D2 and D3: sequential arms, and Sonnet labels only for B.
- D4: the plan trained in Columbus and Seattle and tested on other streets of the same cities. Here no arm
  trains in either. That matches the decision note of the same day ("the test cities stay out"), which the
  plan approved later that day did not follow.
- D5: one city carries the decision.
- D6: the tau rule and the recall clause. The plan named neither.
- D8: Laurens was a training and dev city in the plan. Here it trains nothing and is a descriptive test.
- D11: the `side_intervals` readout is deferred.
- D16: the plan read every arm at 95% on one test set, with no correction for several candidates.
- D17: the plan names `footway_segmentation.py` (#47) for C and gives it no score. C here is that segmenter
  plus #201's walkway share.
- D18: the plan scores the Worcester pilot once at the end. It has not landed, so no pilot read is defined.
- The training set is the 40,000-view teacher batch Jon approved on 2026-12-14, not the #203 / #209 /
  PR 231 views.

Choices made here that are open to review but were not put to Jon: B's head grid, seeds 0 to 2 and the 30 m
buffer. From the second review, also: the candidate set for tau; FAILS for a candidate with no operating
point or no absent call; Sonnet's fallback to 0.28; the pooling of DINOv2's grid; measuring the same-seed
spread at the freeze; A's handling of truncated files; the tuple bootstrap key; the labels pin; S4's look
at tau in Seattle; and two new flags (section 8).

| # | Decision | DECIDED (2026-12-15) | Not chosen |
|---|---|---|---|
| D1 | **Bench streets in training?** | **Excluded from train and val.** All 562 such sent views are in Columbus or Seattle, so D4 already removes them; the rule stays as an assertion (section 4, rule 1). | Keep them in training. |
| D2 | **Sequential arms.** | A is trained only if B does not pass. If B-v2 passes where B did not, A is run only if Jon then chooses it over adopting B-v2 (D14). As approved on 2026-12-14 and recorded on #220 (section 13). | The 2026-12-12 plan: A and B both run; if both pass, prefer A unless B's AUC is higher with CI lower bound > 0. |
| D3 | **B's labels.** | Sonnet teacher labels only. As approved on 2026-12-14 and recorded on #220 (section 13). | The 2026-12-12 plan also listed inventory labels near each view and PS crowd labels mapped to views. |
| D4 | **Seattle and Columbus in training.** | **Dropped from train and val entirely, on every street** (2,642 train and 250 val sent views; section 4, rule 0). P1 and H2 are tests in cities no arm has trained in. It covers every trained arm, A included. **Changed from the provisional default.** S6 reads the variant with the two cities put back. | The provisional default: keep their non-bench streets (2,066 train views after the rules), with the 30 m buffer. |
| D5 | **One city carries the decision.** | Columbus (P1, truth per location) alone decides. Seattle and Laurens are reported; their truth is per side. | Require a second clause on Seattle. |
| D6 | **Operating point and its bars.** | tau at a dev false-alarm rate of at most 2%. Clause 3 (the plan's): precision >= 0.90, which this sample (47% absent) makes nearly automatic. Clause 4 (new): recall no more than 0.10 below Sonnet's at the same dev false-alarm rate. The dev streets are Columbus streets and are in no training list (D4). Open: the test false-alarm rate at which the two recalls are compared (J2). | Another false-alarm level; another recall margin, or an absolute recall bar; or no clause 4. |
| D7 | **Margins.** | Non-inferiority to Sonnet at -0.03; C beaten with the interval's lower bound above 0 (both from the approved plan). At -0.03, a B that is truly 0.02 below Sonnet usually reads INCONCLUSIVE and A is trained (section 8, power). | Another margin. |
| D8 | **Laurens (H3).** | Kept as a descriptive check, not a gate: the 706 answered GSV views on #209's test sides. No arm trains in Laurens. | Drop H3; or train on Laurens GSV views, as the plan said. |
| D9 | **Evansdale IA as a held-out test city.** | **Not in this round.** | Run it as a second held-out city; it has no truth, so one would have had to be registered first. |
| D10 | **Columbia SC.** | Read once after the freeze, reported, no veto on adoption (as the approved plan). Its truth and metric need their own registration first. | Make it a gate. |
| D11 | **`side_intervals` readout per arm.** | Deferred to the dense-view step (a change from the approved plan). | Run it now on the 2-3 views per side. |
| D12 | **The 7,824 unsent views.** | **Labelled now** (about $14.50) as a reserve for a later, separately registered round. Not used in this bake-off's training, val or test, and their answers are not read by it (section 4). Labelled as a teacher run of its own (`reserve`), so the pool's `answers.csv` never changes. **Changed from the provisional default.** | The provisional default: leave them unlabelled this round. |
| D13 | **`cannot_tell` and Teaneck.** | Drop the 157 views; keep Teaneck's other views in training. The cause in Teaneck is snow (section 4). Open: the 133 labelled views on its snow streets (J4). | Train a can't-tell output, or drop Teaneck. |
| D14 | **If DINOv3 does not pass and DINOv2-L does** (at its 99% level). | Jon decides at that point between adopting B-v2 and running A. Open: what B-v2's pass is worth if he runs A and A does not pass (J3). | Trigger A regardless. Or make B-v2 descriptive only and give its 0.5% to B. |
| D15 | **A's training labels.** | Fixed in A's amendment. The human-truth cities (D4, D8), the held-out cities and third-party panoramas (D20) are excluded for A too. | |
| D16 | **Three candidates, one test set.** | Every candidate is read on all 360 P1 test streets, and the one-sided 2.5% of clauses 1 and 2 is divided B 1.5% / B-v2 0.5% / A 0.5%. A's design is still written after B's results; its rule and its stricter level cover that, not a fresh set. | Split P1 test into two halves by a seeded hash, one sealed for a later candidate: no reuse at all, but B's power at a true -0.01 falls from 0.63-0.90 to 0.42-0.68. |
| D17 | **C's score.** | #201's per-view walkway share (`nosidewalk_zeroshot.py bands`) on the label maps of `footway_segmentation.py segment`, the script the plan names. | Another readout of the same label maps: a new arm with no earlier result. |
| D18 | **Massachusetts pilot.** | Held out and never trained on. Not scored in this round, because it has not landed; if it lands before the freeze, read once after it under its own amendment. | Wait for the pilot before freezing. |
| D19 | **Rule 3 on sent views or on the rendered pool.** | **The rendered pool** (`drop_one_pano_one_split_pool`; 46 sent train views dropped). It already covers the reserve of D12: the 16 sent train views that share a panorama with 10 unsent test and 6 unsent val views are out, and the column does not change with what is sent later. | The sent views alone (`drop_one_pano_one_split`; 30 dropped). |
| D20 | **The 20 third-party photosphere views** (10 panoramas: 18 views Knox, 2 Pittsburgh; 64-character pano ids; all train: 17 no, 1 yes, 2 `cannot_tell`). | **Excluded** (section 4, rule 5; 18 labelled train views): user-contributed photospheres, not Google's car imagery, so camera, height and framing differ from every evaluation view. The test is on the pano id: Google's own only if exactly 22 characters and not starting with `CIHM0og` (section 4, rule 5). It applies to every list of every arm and finds only these 20. | Keep them: 18 more train labels from another camera, 17 of them no. |

## 15. Second review, and four open items for Jon (2026-12-15)

Findings by Gemini 4 Neon (gemini-4-neon-high) via Google Antigravity CLI; triage by Fable 5.2 (claude-fable-5-2) and Opus 5.5 (claude-opus-5-5). Gemini
reviewed this doc at 01b11c6 (6 findings, R1 to R6 below), then answered one follow-up that asked for a
sanity check of every decision of section 14. The triage checked each point against this doc and, where it
carries a count, against the local data (read only). **This revision changes none of Jon's decisions.**
Where the triage agrees that a decided choice carries a risk, the table says so and the choice stands.

**Items for Jon, 2026-12-15, before training. Decided by Jon on 2026-12-15: every item as recommended**
(J1 yes, J2 yes, J3 yes, J4 keep, J5 no change). The text below keeps the question as it was put. Each is a new design choice
that the review raised, with a recommendation. J1 and J4 change what B trains on; J2 and J3 change how the
test is read. Jon answered on 2026-12-15 (above); the answers bind sections 3 to 11 as each item states.
His answers go into a dated revision.

**J1. A black-frame mask in B's training?** (from D4)

- **Decided (Jon, 2026-12-15): as recommended.**

- **Why it is open:** 205 of P1's 1,767 test views (11.6%) and 75 of its 766 dev views are padded. The
  train list has 12 of 29,321 and the val list 2 of 3,718 (section 10). A head that has never seen the
  black strip may score those views differently, and the primary AUC cannot tell that from an unseen-city
  effect.
- **Recommendation: yes, mask a fixed 12% of the train and val views.** Before feature extraction, a view
  with `int(sha256("ns-bakeoff-220-pad:<view_id>").hexdigest()[:8], 16) / 2**32 < 0.12` has every pixel
  whose ray is more than 56.25 deg below the horizon set to black. That is the strip of section 10 (14.0%
  of the view), and 12% is the padded share of P1 test. Views that are already padded are left alone. Each
  view still has one stored feature; the same masked views serve B, B-v2 and the variant heads; the
  teacher labels are unchanged (Part 1 found Sonnet's answers unmoved by the padding). No dev, test or
  human-truth view is altered, and no list or pin changes.
- **Why:** it costs almost no compute and uses no test label or score. Truncated files will also turn up
  wherever the model reads the lab store (#238), so it needs this beyond the test. The price is that about
  3,500 train views lose the nearest 1.7 m of ground.
- **As the doc stands:** no mask. S3 reads padded and full-size views apart, and a flag reports a gap
  above 0.03, after the verdict.
- **Not recommended:** blacking out the strip in every view, test views included. It removes the mismatch
  outright, but it alters the P1 views Sonnet was scored on and hides ground in every production view.

**J2. Clause 4: compare the two recalls at one test false-alarm rate?** (from D6)

- **Decided (Jon, 2026-12-15): as recommended.**

- **Why it is open:** as written, X is read at its dev tau and Sonnet at its own, and the two can land at
  different false-alarm rates on test. Sonnet's scores are a coarse grid: of its 12,204 "no" answers in
  the pool, 30% sit at exactly 0.12, 21% at 0.18 and 16% at 0.28. One step of that grid can move its
  recall by more than the clause's 0.10 margin. At 0.28 its test false-alarm rate is already 2.4%, so
  whether its dev tau is 0.28 or a step lower turns on whether 7 or 8 of the 390 dev present views score
  at or below 0.28. A candidate with continuous scores sits near 1.8% either way. A tau that drifts to a
  higher test false-alarm rate also makes the clause easier to pass, and clause 3 does not catch that.
- **Recommendation: yes.** Clause 4 compares X's and Sonnet's recall at a P1 test false-alarm rate of
  exactly 2%, each read off its own ROC as section 6 defines it, on the views both score. The 0.10 margin,
  the point-estimate bar and the paired 95% CI for FAILS stay. tau from dev stays the frozen operating
  point: clause 3 is read at it, and the recalls and test false-alarm rates at both taus are still
  reported, with the 4% flag of section 8.
- **As the doc stands:** each at its own dev tau (D6). That reading tests the threshold that would be
  deployed and never uses a test label to place a threshold.

**J3. If A is run after a B-v2 pass and does not pass, can B-v2 still be adopted?** (from D14)

- **Decided (Jon, 2026-12-15): as recommended.**

- **Why it is open:** D14 lets Jon run A when B does not pass and B-v2 does. Nothing says what follows if
  A then fails or is inconclusive, or if A passes as well.
- **Recommendation: a pass stands.** B-v2 passed at its own level, on a read made before A existed. Section
  8's bound is on any candidate passing wrongly, so it holds whichever passing candidate is adopted. If A
  does not pass, B-v2 can be adopted. If A passes too, Jon chooses between two passing candidates and no
  new read is needed.
- **As the doc stands:** undefined.

**J4. The 133 labelled views on Teaneck's snow streets.** (from D13)

- **Decided (Jon, 2026-12-15): as recommended.**

- **Why it is open:** D13 kept Teaneck's other views before the cause was known. It is snow (section 4). On
  those 36 streets Sonnet answered no on 82 of the 133 labelled views (62%), against 26% on Teaneck's
  other streets, at a median confidence of 72 to 80 against 96. Some of those "no" labels are probably snow
  over a sidewalk.
- **Recommendation: keep them, as D13 reads.** The 110 train views are 0.4% of the train list, and their
  soft labels already carry Sonnet's doubt. The lists have no capture date, so the same rule could not
  find snow anywhere else. The pins stay. S1 reports Teaneck apart, as it does every city.
- **The alternative:** drop the labelled views of the 36 streets from train and val (110 and 13), re-pin
  both lists, and read S1 with and without the 10 test views.

**J5. Down-weight low-confidence "no" labels in B's training?** (from Jon's blind spot-check, 2026-12-15)

- **Decided (Jon, 2026-12-15): as recommended.**

- **Why it is open:** Jon rated 150 blind teacher views from the 30 training cities (branch
  `220-teacher-spotcheck`, `docs/ns-teacher-spotcheck-220.md`; none from a test city). Weighted to the
  36,775-view frame, Sonnet's error is 6.0% [2.9, 12.2]: 13.3% [6.7, 24.6] of its "no" answers and 2.7%
  [0.7, 10.2] of its "yes" answers. Of its "no" answers below confidence 80, 8 of 18 rated cards were wrong;
  at 80 or above, 2 of 46.
- **What the doc already does:** B's target is Sonnet's `p_present` as a soft label (section 3), so a
  low-confidence "no" already enters as a weak label. On the 132 rated yes/no cards (unweighted, median
  cards left out), mean `p_present` tracks Jon's present rate in the bulk of the data (0.1 bin: 0.15 against
  0.05; 0.2 bin: 0.28 against 0.25; 0.9 bin: 0.96 against 1.00); the 0.3 to 0.8 bins hold 12 cards in all
  and run under Jon's rate.
- **Recommendation: no change; keep the soft label as registered.** It already down-weights the uncertain
  "no" labels, and 150 cards are too few to fit a recalibration without overfitting. S8 (hard labels)
  already measures how much the soft label matters.
- **The alternative:** drop or down-weight Sonnet "no" labels below confidence 80 in train and val, and
  re-pin both lists.

**Every review item, with the triage's verdict.** R1 to R6 are the review's findings. The D rows are the
follow-up's "risky" calls, split where one call makes several points.

| Item | Gemini's point | Verdict | In this revision |
|---|---|---|---|
| R1 | tau: which dev views supply the candidate values (824, 766 or 390), and what happens when none qualifies. | Confirmed | Section 8 names the candidates (the 766 with a truth), the rate's denominator (the 390 present) and the one case with no operating point. |
| R2 | FAILS covers neither a candidate with no operating point nor a tau that calls nothing absent (precision 0/0). | Confirmed | Both are FAILS (section 8). Clause 3's interval skips replicates with no absent call. Added by the triage: Sonnet without an operating point is read at 0.28. |
| R3 | The pin amendment comes before any val score, yet asks for the spread of one seed run twice, and B early-stops on val. | Confirmed | The spread is measured at B's freeze (section 11, rule 2). |
| R4 | DINOv2's 73 x 73 and 55 x 55 grids do not divide by 4 for the 4 x 4 pool. | Confirmed | The pooling is pinned to `adaptive_avg_pool2d`, bins written out (section 3). Input sizes are unchanged; Gemini's other route, 1,008 and 784 px, resizes the view more. |
| R5 | No threshold is named for "share called absent" on the 16 `cannot_tell` test views. | Confirmed | The arm's tau; quartiles only for an arm without one (section 4). |
| R6 | A's view score does not say to pad a truncated file before resizing, nor to leave black pixels out. | Confirmed | Section 3: the renderer's padded frame, its black part outside the maximum, the same skipped views. |
| D4 | Padded views: 12 in train, 205 in P1 test, so an unseen-city effect and a black-frame effect are mixed. | Confirmed (already in section 10) | The triage agrees this is a risk of D4. The decision stands. J1. |
| D4 | tau is fitted on Columbus dev, so clauses 3 and 4 use an operating point from the test city. | Partly valid | True, and D6 says the dev streets are Columbus. Clauses 1 and 2 need no threshold. Section 8 now says so, and S4 adds a descriptive look at tau in Seattle. |
| D4 | Section 13 called D4-for-A "this doc's reading" while section 14 said DECIDED. | Confirmed | Stated as decided: D4 covers every trained arm (sections 3, 13, 14). |
| D5 | One city decides, on an inventory that is not field verified. The H2 and H3 flags only catch B below C. | Partly valid | The triage agrees it is the main limit on how far the verdict travels. It is Jon's choice and stands; section 5 already says the inventory is not field verified. Added: a flag for B more than 0.03 below Sonnet on H2 or H3. |
| D6 | tau rests on 7 of 390 views. Clause 4 compares recalls at unmatched test false-alarm rates. Clause 3 is nearly empty. | Confirmed | tau's noise is now stated (section 8); clause 3's weakness already was. The triage agrees on clause 4: J2. The decision stands until Jon answers. |
| D7 | Low power inside the margin; -0.03 more than doubles the ranking error. | Confirmed (already in section 8) | The margin is the approved plan's and stands. One sentence added on its relative size (0.053 against 0.023). |
| D12 | Reserve answers appended to the pool's `answers.csv` could reach the build. | Confirmed as a hazard | The reserve is a run of its own. The pool's file is unchanged (checked) and its labels are pinned (section 4). |
| D12 | The reserve's labels sit idle. | Rejected | Jon's choice, about $14.50, for a separately registered round. |
| D13 | Teaneck's cause was unexamined, and the "truth-blind look" clause could reopen D13 and break the pins. | Partly valid | The cause is recorded: snow. The clause is closed and no rule follows here. The labelled views on those streets go to Jon: J4. |
| D14 | Clashes with D2's wording. Undefined if A is run after a B-v2 pass and does not pass. | Confirmed | D2 reworded (section 14). The fallback is J3. |
| D15, D16 | A is designed after B's and C's test results, so the shared bound is not rigorous for A. | Confirmed (already in section 8) | The triage agrees it is the weakest point of the error control. Jon chose the shared budget over a sealed half (D16), and it stands. |
| D16 | B-v2's 0.5% costs B power. | Confirmed (already in the power table) | No change: 0.63-0.90 against 0.71-0.93 at a true -0.01. |
| D16 | The choice between B and B-v2 is made after the results; clauses 3 and 4 sit outside the error budget. | Rejected | The bound is on any candidate passing wrongly, so it holds for whichever passing candidate is adopted. Clauses 3 and 4 only add bars a candidate must also clear, so they can lower the chance of a wrong pass, never raise it. |
| D20 | An id length of 64 is a brittle test, and it was not applied to S1, the reserve or A. | Confirmed | Rule 5 now tests for exactly 22 characters and no `CIHM0og` prefix, on every list of every arm. Recount: the same 20 views, none on any other list, no count or pin changes. The city pano lists hold 1,405 third-party ids that the old test would have missed. |
| D1 to D3, D8 to D11, D17 to D19 | Called sound. | Agreed | No change, except D2's wording (for D14). |
| not a finding | From the review's reasoning: a composite bootstrap key changes the cluster order, so reference intervals may not reproduce. | Confirmed | The key is a tuple with an integer id (section 7). |

<!-- RESULTS BELOW ARE WRITTEN AFTER THE PRE-REGISTRATION ABOVE -->
