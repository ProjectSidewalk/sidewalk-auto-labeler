# NoSidewalk Phase 1 bake-off: pre-registration (#220)

**Status: every decision of section 14 is DECIDED (Jon, 2026-12-15). Nothing below has run.**
No arm has been trained, no DINO feature extracted, and no arm scored on any view named here. This doc fixes
the arms, data, splits, metrics and decision rule first. Results go below the marker at the end. From this
commit on, a changed rule is a dated amendment, and the number it touches becomes exploratory. Written by
Claude Fable 5.2 (`claude-fable-5-2`). Branch `220-phase1-bakeoff`.

History, all of it before anything ran:

- **2026-12-14:** first draft (fa7b569), then a revision after Claude Opus 5.5 (`claude-opus-5-5`) reviewed
  it (b8d05c1). Every choice that was Jon's was marked provisional.
- **2026-12-15:** Jon decided them, in chat with the coordinating session (sections 13 and 14). Two decisions
  differ from the provisional defaults: no arm trains in Columbus or Seattle (D4), and the 7,824 unsent
  views are labelled now as a reserve that this round does not use (D12). Evansdale IA is not in this round
  (D9).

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
  (D12, about $14.50) is a teacher-batch run, outside the bake-off.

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
  4 x 4 average-pooled patch grid (16 x 1,024-d), both stored once.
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
- **Its exclusions,** for training and validation data alike: every city with a human-truth set of section
  5 (Columbus, Seattle and Laurens; D4, D8) and every held-out city of section 9. GSV panoramas only. With
  those three cities out, the bench-street and 30 m rules of section 4 have nothing left to remove.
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
5. **Third-party photospheres (D20).** 20 sent views (18 Knox, 2 Pittsburgh) on 10 panoramas have
   64-character pano ids: user-contributed photospheres, not Google's car imagery. All 20 are train (17 no,
   1 yes, 2 `cannot_tell`), none among rule 3's drops. They are dropped: 18 more labelled train views. No
   column flags them; the build finds them by pano id length (64).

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

**Pins.** Each is the sha256 of a list's view ids, sorted, one per line (LF, UTF-8, with a final newline).
The build must reproduce all of them before training, and the pin amendment repeats them.

| List | Views | sha256 |
|---|---|---|
| the pool: the 40,000 sent views | 40,000 | `2c22d5b359e5e21970561a17114c8f5df697720404be280e4d9036650f1b7f59` |
| train | 29,321 | `9403929ff6442229aab7efe1d5db1342e60ce60d9a6158d8fca6283ed580dea0` |
| val | 3,718 | `f96216a71b649b3d68b6f5d7bb6299e7302f5d0aeb487622642481c453cb6a4b` |
| teacher test (S1) | 3,856 | `a25fffb552dbe47f74bf66b0989dfe764d15449d6cee28bb53e812f02d33fe9c` |
| S6's train list (section 6) | 31,387 | `9d6ece5a1548022f63bd3b64328e6078d353f66b8e1ec279e4529c4f9301439d` |

The pool is the 40,000 views of the first 122 batches, submitted between 2026-12-15T02:35Z and 04:12Z
(`submitted_at` in the gitignored `runs/_teacher/main/batches.json`; `batch_id` in `answers.csv`). Once the
reserve is labelled (D12), `answers.csv` holds more rows than that. So the build takes the pool from those
batches and checks it against the pin, not from whatever has an answer.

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

**The 157 `cannot_tell` answers.** 83 are in Teaneck NJ (4.8% of its 1,718 sent views; no other city reaches
1.3%), on 69 panoramas and 36 streets, all from full-size 16,384 x 8,192 store files. **The cause has not been
examined; no image was opened.** Handling:

- train and val: dropped (rule 2). Teaneck stays in training: 1,254 of its views are in the train list and
  227 in the val list.
- test: the 16 are outside S1, because the teacher gave no label. Each arm's scores on them are reported
  (median, share called absent).
- human-truth sets: every arm scores every view. Sonnet is unobserved where it answered `cannot_tell` (1 of
  the 1,767 primary views), so comparisons with Sonnet are on the views it answered.
- A truth-blind look at the Teaneck views is allowed before training. Any rule that follows from it is a
  dated amendment, applied to every city and split, before any training.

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
rule. Sonnet is also shown at its frozen 0.28 (PR 230), which no rule here depends on. Each arm's recall at
a test false-alarm rate of exactly 2% (ROC interpolated linearly) is reported beside these. It removes the
dev-to-test noise in tau and enters no rule.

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
  as #201 and PR 230) and by lowest view.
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
- **Cluster key:** a street is `<city>:<street_edge_id>` everywhere, because PS street ids are per city.
  `nosidewalk_zeroshot.bootstrap` groups rows by the bare `street_edge_id` field. That is right for one city
  at a time and wrong for S1: the teacher test split's 668 streets would collapse into 639 clusters. So the
  scoring script writes the composite key into that field before it calls the function, for every set.
- **Paired differences** compute every arm on the same resampled streets.
- The bootstrap does not include seed variance; the per-seed range shows it.
- **Three candidates, one error budget.** B, B-v2 and A can each be read on P1 test, so section 8 divides
  the one-sided 2.5% of clauses 1 and 2 among them in advance. Everything else is secondary or descriptive
  and carries no correction.
- **Reproduction gate.** Before any arm's human-truth score is computed, the scoring code must reproduce
  Sonnet's P1 number (0.9773 [0.9672, 0.9854], n 1,766) and PR 231's Seattle view AUC (0.947 [0.934, 0.959]).

## 8. Decision rule

**Operating point.** For each arm, and for Sonnet, tau is the largest score value seen on P1 dev at which at
most 2% of the dev present views it scores are at or below it (7 of 390 when all are scored). This is the
matched false-alarm point #220 asks for. P1 dev is used for tau only. B's setting is frozen before any dev
score exists. If more than 2% of the dev present views share an arm's lowest score, no value qualifies and
the arm has no operating point. A candidate without one fails clauses 3 and 4. C can end up without one,
since a walkway share can be exactly 0 on many views; it is then reported as such, with its false-alarm rate
and recall at score 0 on dev and on test. Clause 1 needs only C's AUC and is not affected.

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
   transfer from dev to test.
4. **Recall at the matched false-alarm point (new; DECIDED 2026-12-15, D6):** recall of `absent` at X's tau is no
   more than 0.10 below Sonnet's recall at Sonnet's tau, on the views both score (point estimates; paired 95%
   CI and both test false-alarm rates shown). For scale: at its frozen 0.28 Sonnet has recall 0.884 at a test
   false-alarm rate of 2.4% (22 of 935).

Clauses 3 and 4 are bars on point estimates, as the approved plan wrote clause 3. The asymmetry with clauses
1 and 2 is intended: a candidate passes them on the point estimate and FAILS them only when the whole 95% CI
is on the wrong side.

**Outcomes for a candidate**

- **PASSES:** all four clauses hold.
- **FAILS:** clause 1's interval has an upper bound below 0, or clause 2's an upper bound below -0.03 (both
  at its level), or clause 3's 95% CI upper bound is below 0.90, or clause 4's paired 95% CI upper bound is
  below -0.10.
- **INCONCLUSIVE:** otherwise.

**What follows**

- **B passes:** B is the Phase 1 per-view model. Its backbone revision, head weights and tau are frozen and
  committed. A is not trained in this round. The held-out reads of section 9 follow. If B-v2 passes too, the
  report says so; preferring it to B (on licence grounds, say) is Jon's choice and needs no new read.
- **B does not pass and B-v2 passes** (at its 99% level): Jon chooses between adopting B-v2 and running A
  (D14).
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
power estimate.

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
below 0; a per-seed P1 range above 0.01; an arm scoring under 95% of P1 views; padded views more than 0.03
AUC below full-size ones.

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
  of the 1,767 test views and 75 of the 766 dev views are padded, each at least 14% black. So the trained
  arms meet the black frame almost only at test time, and "no effect" was shown for Sonnet only. S3 reads P1
  on full-size and on padded views for every arm.
- #238 (the store itself) stays open.

## 11. Run rules

1. This doc is reviewed, then pushed, before any step below.
2. **Pin amendment** (dated, before any val, test or human-truth feature or score exists). Marked TODO until
   then: the scoring script and `docs/data/ns_bakeoff_220/` do not exist yet. It records:
   - the exact checkpoint revisions (DINOv3's checked against the Hub, DINOv2-L's pinned) and the resolution
     used;
   - B's environment (torch, transformers, CUDA, GPU model) and C's;
   - B's determinism settings: how torch, numpy, Python and the data loader are seeded, `cudnn.benchmark`
     off, and whether `torch.use_deterministic_algorithms` is on. If it cannot be on, the measured spread of
     one seed run twice is recorded instead;
   - the script names and LF sha256: C's two scripts, B's, and the scoring script;
   - the final train and val view lists' counts and sha256, which must equal section 4's pins, and the P1
     manifest.
3. Order: C's segmentation job (it produces scores, and no metric is computed yet); B's and B-v2's features,
   heads, selection and freeze; the variant heads of S6 to S8; tau on P1 dev for C, B, B-v2 and Sonnet; then
   every test set, **read once per arm**, with C, B, B-v2 and the variants in the same scoring run. No arm is
   retrained after one of its test numbers is seen. Anything run afterwards is labelled exploratory.
4. A only on the trigger of section 8, with its own amendment first.
5. The held-out reads of section 9 come last.
6. GPU work goes through `sbatch` on klone, never a login node, and nothing runs on Tillicum. The bake-off
   makes no paid API call; labelling the reserve (D12) is a teacher-batch run.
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
- Not in existence: any DINO feature of a NoSidewalk view, any head, any A config.

## 13. Not verified

- **The arms as stated** (C, then B, then A only if B does not pass; B on Sonnet teacher labels). The
  coordinating session reports that Jon approved this in chat on 2026-12-14. This author did not see that
  chat. The coordinating session recorded it on #220 on 2026-12-14, replacing the 2026-12-12 plan in which
  A and B both ran:
  https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/220#issuecomment-7724310646
- **Jon's decisions of 2026-12-15** (section 14) reached this author through the coordinating session, from
  its chat with Jon. This author did not see that chat either. As of this commit they are not recorded on
  #220.
- **D4 and arm A:** the decision was stated for the teacher batch's train and val views. Applying it to A's
  training data too is this doc's reading of its purpose, which is to make P1 and H2 unseen-city tests.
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
- **Teaneck's `cannot_tell` views:** cause not examined.
- **H3's size:** 706 answered GSV views lie on the 144 scored test sides; PR 231 reports 705 scored. Why 2
  rows of `views_gsv.csv` have no Sonnet answer was not looked into.
- **B1's per-card key and Jon's export** are outside the repo (a session scratch directory, pinned by sha256
  in `docs/data/ns_stretch_220/score.json` on branch `220-ns-review-sheet-impl`). That file and
  `docs/nosidewalk-side-intervals-eval.md` are not in this branch's history.
- **The 12 settings of B's grid** are a default chosen here, not a tuned or tested choice.

## 14. Decisions: all DECIDED by Jon, 2026-12-15

Jon decided every item below on 2026-12-15, in chat with the coordinating session (section 13). D2 and D3
were approved the day before and are recorded on #220. **Two decisions differ from the provisional defaults
of the reviewed draft: D4 and D12.** D9 settles its open question as no.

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
buffer.

| # | Decision | DECIDED (2026-12-15) | Not chosen |
|---|---|---|---|
| D1 | **Bench streets in training?** | **Excluded from train and val.** All 562 such sent views are in Columbus or Seattle, so D4 already removes them; the rule stays as an assertion (section 4, rule 1). | Keep them in training. |
| D2 | **Sequential arms.** | A is trained only if B does not pass. As approved on 2026-12-14 and recorded on #220 (section 13). | The 2026-12-12 plan: A and B both run; if both pass, prefer A unless B's AUC is higher with CI lower bound > 0. |
| D3 | **B's labels.** | Sonnet teacher labels only. As approved on 2026-12-14 and recorded on #220 (section 13). | The 2026-12-12 plan also listed inventory labels near each view and PS crowd labels mapped to views. |
| D4 | **Seattle and Columbus in training.** | **Dropped from train and val entirely, on every street** (2,642 train and 250 val sent views; section 4, rule 0). P1 and H2 are tests in cities no arm has trained in. Applied here to every trained arm, A included. **Changed from the provisional default.** S6 reads the variant with the two cities put back. | The provisional default: keep their non-bench streets (2,066 train views after the rules), with the 30 m buffer. |
| D5 | **One city carries the decision.** | Columbus (P1, truth per location) alone decides. Seattle and Laurens are reported; their truth is per side. | Require a second clause on Seattle. |
| D6 | **Operating point and its bars.** | tau at a dev false-alarm rate of at most 2%. Clause 3 (the plan's): precision >= 0.90, which this sample (47% absent) makes nearly automatic. Clause 4 (new): recall no more than 0.10 below Sonnet's at the same dev false-alarm rate. The dev streets are Columbus streets and are in no training list (D4). | Another false-alarm level; another recall margin, or an absolute recall bar; or no clause 4. |
| D7 | **Margins.** | Non-inferiority to Sonnet at -0.03; C beaten with the interval's lower bound above 0 (both from the approved plan). At -0.03, a B that is truly 0.02 below Sonnet usually reads INCONCLUSIVE and A is trained (section 8, power). | Another margin. |
| D8 | **Laurens (H3).** | Kept as a descriptive check, not a gate: the 706 answered GSV views on #209's test sides. No arm trains in Laurens. | Drop H3; or train on Laurens GSV views, as the plan said. |
| D9 | **Evansdale IA as a held-out test city.** | **Not in this round.** | Run it as a second held-out city; it has no truth, so one would have had to be registered first. |
| D10 | **Columbia SC.** | Read once after the freeze, reported, no veto on adoption (as the approved plan). Its truth and metric need their own registration first. | Make it a gate. |
| D11 | **`side_intervals` readout per arm.** | Deferred to the dense-view step (a change from the approved plan). | Run it now on the 2-3 views per side. |
| D12 | **The 7,824 unsent views.** | **Labelled now** (about $14.50) as a reserve for a later, separately registered round. Not used in this bake-off's training, val or test, and their answers are not read by it (section 4). **Changed from the provisional default.** | The provisional default: leave them unlabelled this round. |
| D13 | **`cannot_tell` and Teaneck.** | Drop the 157 views; keep Teaneck's other views in training. | Train a can't-tell output, or drop Teaneck. |
| D14 | **If DINOv3 does not pass and DINOv2-L does** (at its 99% level). | Jon decides at that point between adopting B-v2 and running A. | Trigger A regardless. Or make B-v2 descriptive only and give its 0.5% to B. |
| D15 | **A's training labels.** | Fixed in A's amendment. The human-truth cities (D4, D8) and the held-out cities are excluded for A too. | |
| D16 | **Three candidates, one test set.** | Every candidate is read on all 360 P1 test streets, and the one-sided 2.5% of clauses 1 and 2 is divided B 1.5% / B-v2 0.5% / A 0.5%. A's design is still written after B's results; its rule and its stricter level cover that, not a fresh set. | Split P1 test into two halves by a seeded hash, one sealed for a later candidate: no reuse at all, but B's power at a true -0.01 falls from 0.63-0.90 to 0.42-0.68. |
| D17 | **C's score.** | #201's per-view walkway share (`nosidewalk_zeroshot.py bands`) on the label maps of `footway_segmentation.py segment`, the script the plan names. | Another readout of the same label maps: a new arm with no earlier result. |
| D18 | **Massachusetts pilot.** | Held out and never trained on. Not scored in this round, because it has not landed; if it lands before the freeze, read once after it under its own amendment. | Wait for the pilot before freezing. |
| D19 | **Rule 3 on sent views or on the rendered pool.** | **The rendered pool** (`drop_one_pano_one_split_pool`; 46 sent train views dropped). It already covers the reserve of D12: the 16 sent train views that share a panorama with 10 unsent test and 6 unsent val views are out, and the column does not change with what is sent later. | The sent views alone (`drop_one_pano_one_split`; 30 dropped). |
| D20 | **The 20 third-party photosphere views** (10 panoramas: 18 views Knox, 2 Pittsburgh; 64-character pano ids; all train: 17 no, 1 yes, 2 `cannot_tell`). | **Excluded** (section 4, rule 5; 18 labelled train views): user-contributed photospheres, not Google's car imagery, so camera, height and framing differ from every evaluation view. No column flags them; the build finds them by pano id length (64) and prints the count. | Keep them: 18 more train labels from another camera, 17 of them no. |

<!-- RESULTS BELOW ARE WRITTEN AFTER THE PRE-REGISTRATION ABOVE -->
