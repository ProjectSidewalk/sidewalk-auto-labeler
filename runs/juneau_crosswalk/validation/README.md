# Juneau AI Crosswalk labels: validations on juneau-test

Jon validated the AI Crosswalk labels sent to juneau-test (issue #168, 3,579 labels,
`rampnet-crosswalk@ebad379b5f7c`, min confidence 0.23, range gate 5.625 deg) on 2026-11-17.
The test database is not backed up, so the votes are snapshotted here.

The labels come from `runs/juneau_crosswalk` (3,525) and `runs/juneau_expansion_crosswalk` (54),
both made by `scripts/detect_from_store.py --records`. Their manifests' `pixels.store` is the
scratch copy of the store the detector read on klone, which is purged storage; the durable
source of those pixels is the PS pano store (`juneau-ak`). Their `pixels.records.path` is the
klone checkout the runs started in, and a resume is bound to it.

| File | What |
|---|---|
| `juneau_test_votes_<date>.csv` | One row per validation: `label_uid` (`juneau-ak:<label_id>`; label ids are per city), pano and pixel, dip below the horizon, the label's stored lat/lng, confidence, Agree/Disagree/Unsure, validator `user_id`, time, and the validator's comment. |
| `random_sample_2026-11-17.json` | The seeded random draw for an unbiased precision check: 50 labels from the 2,717 an OSM-proximity rule would keep and 30 from the 862 it would drop. The rule is recorded in the file. It was a candidate only, and it is not adopted. |

**Who voted.** Every vote is Jon's, cast under two accounts. Nobody else validated these labels (checked
on the test DB, 2026-11-18).

| `validator_user_id` | Username on juneau-test | Votes in the CSV | When, in the CSV (PST, 2026-11-17) | Votes in the test DB on 2026-11-18 |
|---|---|---|---|---|
| `4ff63c52-88d6-40bb-ad08-ceff4e14f8bc` | `29vs30oz1c7daxjc` | 236 | 16:20–16:44 | 236 |
| `2d8335ef-daff-4382-afe2-7e1eb6567fd9` | `jonfroehlich` | 114 | 16:52–17:32:34 | 115, the last at 17:56 |

**The CSV is one vote short of the database.** The committed
`juneau_test_votes_2026-11-17.csv` was exported at 17:33 on 2026-11-17 and holds 350 votes
(236 + 114) on 348 labels. When the test DB was read on 2026-11-18 for this table, the
`jonfroehlich` account had 115 votes, the last at 17:56, so one vote was cast after the
export. In the CSV, `juneau-ak:7666` is the only label of the 80-label random sample with no
vote (79 of 80 voted); whether the later vote is on that label has not been checked. The vote
columns of `validator_r3_all_labels_scored.csv`, and so every vote count in
`validator_r3_REPORT.md`, are the CSV's.
**Open (Jon):** re-export the votes from the test DB, then re-score the sample.

The first account is an auto-generated anonymous one: Jon was logged out without noticing, and he
confirmed on 2026-11-18 that those votes are his. Treat both ids as Jon. Two labels have a vote
from each account, both Agree (`juneau-ak:6640`, `juneau-ak:8379`).

The first ~236 votes were **not** a random sample: they came from the validation queue and
the gallery in geographic clusters. Use them to describe failure modes, not to estimate
city-wide precision. The comments name the false-positive classes: own capture-car roof,
brick/paver sidewalk, fence/tree shadows, stairs, turn-lane markings, sidewalks across
driveways, and parking-lot stripes.

## Retired from juneau-test, 2026-12-08

Jon decided to remove these 3,579 labels from juneau-test. They were sent before the Crosswalk
send-path gate existed (PR #206), and his review found too many false positives for prod. They were
**soft-deleted** on 2026-12-08 at about 21:56Z by `retire_test_ai_crosswalk_2026-12-08.sql`. It
filtered on the SidewalkAI user, `label_type = 'Crosswalk'` and model `rampnet-crosswalk@ebad379b5f7c`,
and ran as one transaction guarded to exactly 3,579 rows.

- Rows stay in the database with `deleted = TRUE`, `deleted_by` = Jon's test-DB user id and
  `deleted_source = 'SidewalkAI'`. The table's `label_deleted_provenance_check` constraint requires
  a source, and no UI source fits a pipeline retirement.
- Votes and comments are untouched.
- Undo: set `deleted = FALSE` and the three `deleted_*` columns to NULL, with the same filter.
- **Verified afterwards:** 0 Crosswalk and 4,932 CurbRamp labels, in both the database and
  `/v3/api/rawLabels`. Prod never had AI Crosswalk labels.

The snapshot below was taken read-only, just before the write. It is the complete server-side
record of what was live, so later detector versions can be scored against the same labels and
Jon's votes on them. Label ids are per city: key them as `juneau-ak:<label_id>` (the `city` column).

| File | What |
|---|---|
| `juneau_test_ai_crosswalk_labels_2026-12-08.csv` | All 3,579 labels. Every `label` and `label_point` column (pano, `pano_x`/`pano_y`, lat/lng, street edge, agree/disagree counts), plus `label_ai_info`'s confidence, model id and training date. |
| `juneau_test_ai_crosswalk_validations_2026-12-08.csv` | All 351 `label_validation` rows on them: 211 Agree, 136 Disagree, 4 Unsure. This includes the one vote missing from the 2026-11-17 CSV. |
| `juneau_test_ai_crosswalk_comments_2026-12-08.csv` | All 139 `validation_task_comment` rows on them. |
| `retire_test_ai_crosswalk_2026-12-08.sql` | The write itself. |

The detector outputs behind them are `runs/juneau_crosswalk/results.jsonl` (sha256 `9a0d7421…`)
and `runs/juneau_expansion_crosswalk/results.jsonl` (`fdeb7a50…`). They are git-ignored; copies are
in the klone checkout `repo-xwalk` and the local `storexwalk` worktree. The submission records
beside them stay as they are, as the history of what was sent. A later test send of the same file
must first move the test endpoint's sidecar aside, as for test → prod.

## AI validator scores (`validator_r3_*`)

The production Crosswalk validator (sidewalk-validator-ai round 3, hub
`projectsidewalk/sidewalk-validator-ai-crosswalk@b8498b82eb`, plus the 2025-08 model as a
secondary) scored all 3,579 labels offline on klone, 2026-11-17. The run used
`coord_frame "rig"` crops cut from the PS pano store. The results are in
ProjectSidewalk/sidewalk-validator-ai#114 and `validator_r3_REPORT.md`.

| File | What |
|---|---|
| `validator_r3_labels.csv` | The validator's input rows. Its sha256 is `labels_sha256` in `validator_r3_crops_run.json`. |
| `validator_r3_manifest.csv` | Crop manifest (status, depth, crop size), one row per label. |
| `validator_r3_predictions_r3.csv` | Round-3 predictions. |
| `validator_r3_predictions_2025.csv` | 2025-08 model predictions. |
| `validator_r3_predictions_*_provenance.json` | Model revisions and manifest sha256. |
| `validator_r3_all_labels_scored.csv` | Per-label join of scores, votes and metadata. |

They are copied here because the crops and scratch copies live on klone's scrubbed storage
and in a session scratchpad, both of which are purged.

## Regenerating the snapshot

Read-only on makelab1 (test Postgres, port 6432), then the export:

```sql
-- labels
SELECT l.label_id, l.pano_id, lp.lat, lp.lng, lp.pano_x, lp.pano_y, pd.width, pd.height,
       to_jsonb(i)->>'confidence'
FROM sidewalk_juneau_ak.label l
JOIN sidewalk_juneau_ak.label_point lp USING (label_id)
JOIN sidewalk_juneau_ak.pano_data pd ON pd.pano_id = l.pano_id
JOIN sidewalk_juneau_ak.label_ai_info i USING (label_id)
WHERE l.label_type = 'Crosswalk' AND l.user_id = '51b0b927-3c8a-45b2-93de-bd878d1e5cf4';
-- validations: label_validation (validation_result, user_id, end_timestamp) joined on the same labels
-- comments:    validation_task_comment (label_id, comment) joined on the same labels
```
