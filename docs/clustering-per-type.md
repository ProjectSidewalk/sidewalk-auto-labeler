# Per-type clustering: Crosswalk and NoSidewalk under the server's rule

Study for [SidewalkWebpage#6117](https://github.com/ProjectSidewalk/SidewalkWebpage/issues/6117)
(the umbrella issue: does each label type need its own clustering?) and the labeler follow-up
#210 (one AI Crosswalk label per crosswalk per pano). Measured 2026-12-08 on public `/v3/api`
pulls. Nothing here changes production code: it is one analysis script,
`scripts/clustering_per_type.py`, and a committed snapshot of its inputs.

## Key takeaways

1. **Clustering Crosswalk along a street leg does not work.** It splits more mapped crosswalks than
   the deployed rule in both cities, at every cut tested (4–10 m), because assigning a label to a
   leg at the corner is unreliable: in Teaneck, 34 of its 77 split crosswalks had labels put on
   two legs of one intersection (Figure 1; `data/fig_split_merge.csv`, `split_rate`;
   `data/results/step2_teaneck.json`, `split_cause`).
2. **For human Crosswalk labels, most split crosswalks are labels spread more than 10 m apart,
   not the same-(user, pano) cannot-link.** Dropping the cannot-link entirely fixes 59 of 322
   split crosswalks in Seattle (18%) and 23 of 54 in Teaneck (43%); of the splits that remain,
   205 of 265 and 24 of 32 have labels more than 10 m apart, which no 10 m complete-linkage rule
   can join (`data/results/step2_*.json`, `no_cannot_link_counterfactual`). The cannot-link
   still earns its place: two labels one person placed from one pano are on different mapped
   crosswalks 9 times as often as on the same one in Seattle (2,772 vs 313), though only 1.8
   times in Teaneck (284 vs 154; `same_user_pano_pairs_by_unit`), and dropping it raises
   Seattle's merge rate from 10.4% to 15.5% (Figure 1).
3. **No server change for human Crosswalk labels meets the bar.** Lifting the cannot-link for a
   pair on the same leg within 6 m cuts the split rate by 2–8 points with merges flat; a 15 m radius
   or no cannot-link costs merges in Seattle (Figure 1). Seattle (1,207 crosswalks scored) carries
   this verdict; Teaneck (252) is too small to reject an arm on its own.
4. **AI Crosswalk labels over-split, but "more clusters than legs" cannot rank fixes for
   them.** Under the server's rule, with every AI label under one user, Richmond gets a median
   of 6 Crosswalk clusters per intersection leg. Grouping each pano's detections at 10 m first
   (the proposal in #210) brings that to 2.25 (`data/results/ai_richmond.json`, `arms`). But the
   share of intersections with more clusters than legs saturates with label density: one point at
   each camera position, with no detector at all, scores 70–82% under the same rule, against 92%
   for the AI labels and 3–18% for human labels (Figure 2, `arms.control_*`). Cameras sit about
   5 m apart, and a 10 m complete-linkage cut breaks any dense run of points into pieces at most
   10 m across, so a 25 m radius around a node catches more pieces than legs. The AI detections form such a run: 85% of them have detections from two or
   more other panos within 5 m (`other_panos_within_5m`). Restricting to simple intersections
   (degree 3–5, no other node within 30 m) changes nothing (`simple_nodes_share`). So the
   comparisons between AI rules, and against the human cities, need a crosswalk inventory, not
   this share. Earlier versions of this takeaway, and the #6117 and #210 comments, called the
   "one label per pano" arm a floor. It merges *all* of a pano's detections into one point, though
   a pano at a 4-way intersection can see four crosswalks, so it is an extreme, not a usable rule.
5. **NoSidewalk is mostly multi-label (user, pano) groups**: 53–90% of NoSidewalk labels sit in
   one, and dropping the cannot-link would give 9–28% fewer clusters (`data/results/step1.json`,
   `NoSidewalk`). The NoSidewalk redesign (intervals per block face) is not measured here yet.

## Figures

![Two panels, Seattle against SDOT marked crosswalks and Teaneck against OSM crossings. Each shows five clustering rules as points, split rate on the x axis and merge rate on the y axis, with a dashed line at half the deployed split rate. No point lies left of the dashed line. The along-the-leg rule is to the right of the deployed rule in both panels.](figures/clustering-per-type/split_merge.png)

**Figure 1. Does any clustering rule halve the share of split crosswalks without merging more?**
No. Each point is one rule, scored against an independent inventory by membership: *split* is
the share of mapped crosswalks (with at least 2 matched labels) whose labels fall in 2 or more
clusters, *merge* the share of clusters (with at least 2 matched labels) whose labels come from 2
or more mapped crosswalks. Lower-left is better; the dashed line is the adoption bar set in
#6117. Data: `figures/clustering-per-type/data/fig_split_merge.csv`.

![Horizontal bars of the share of intersections with more Crosswalk clusters than legs, with the median clusters per leg. Human labels: Columbus 3%, Oradell 7%, Seattle 8%, Teaneck 9%, Burnaby 18%, medians 0.3 to 0.8 per leg. Controls with no detector, one point per Richmond camera position: 70% for cameras with a detection and 82% for every camera, medians 1.5 and 1.67. Richmond AI run: 52% with all of a pano's detections merged to one point (median 1.25), 84% with each pano's detections grouped at 10 m (2.25), 87% without the cannot-link (2.75), 92% under the server rule (6).](figures/clustering-per-type/over_legs.png)

**Figure 2. How often does an intersection end up with more Crosswalk clusters than it has legs,
and does that measure tell rules apart?** For human labels, served clusters from the live API;
for the AI run, the server's rule rebuilt offline on the 34,947 detections `send_to_ps.py` would
send from the unsent Richmond Crosswalk run (operational tier 0.23, rig mask, 5.625° range gate),
of which 34,944 are placed by the labeler's flat raycast at 2.6 m (3 rays fall beyond its 25 m
limit). The per-pano bars group a pano's detections by complete linkage on ground position and
place each group at its centroid; "merged to one point" puts every detection of a pano into one
group, which discards real crosswalks where a pano sees several. The green controls put one point
at each camera position and run the same rule: they show that any dense set of points scores
70–82%, so the share alone cannot rank AI rules. The median clusters per leg does separate them.
More clusters than legs is also not always an over-split: divided roads, slip lanes and set-back
crossings can hold two real crosswalks on one leg. It misses over-splits where one leg holds two
clusters while another holds none. Data: `figures/clustering-per-type/data/fig_over_legs.csv`.

## Method

**Inputs** (snapshot in `docs/figures/clustering-per-type/data/`, gzipped): for each city,
`rawLabels` and `labelClusters` for Crosswalk and NoSidewalk, `streets` and
`accessScoreIntersections`, all fetched 2026-12-09T03:45Z (`pulls/fetched_at.txt`). Seattle's
inventory is SDOT's Marked Crosswalks layer (fetched 2026-11-03), Teaneck's is OSM
`footway=crossing` ways plus crossing nodes on no such way, from Overpass at 2026-12-09T03:55Z,
with `crossing=unmarked` and `crossing:markings=no` dropped. The AI run is
`runs/richmond_crosswalk/results.jsonl` from klone (model `rampnet-crosswalk@ebad379b5f7c`,
argmax decode, `keep` border, storage floor 0.05).

**The server's rule, offline.** Per region and type, complete linkage on haversine distance cut at
10 m, with `sys.float_info.max` between two labels of one user on one pano; labels validated
incorrect are left out. Rebuilt on exactly the labels the server clustered (the clusters API lists
them), it reproduces 98–100% of served clusters exactly, so every offline arm is comparable to the
served one. The linkage is `scripts/eval_ps_clustering.py`'s tested `ps_partition`.

**Leg assignment.** A label belongs to the nearest non-grade-separated intersection within 25 m
(AccessScore's attribution radius), then to the incident street edge nearest in bearing (each
leg's bearing taken 12 m along the edge); a bearing margin of at least 15° counts as confident.
Mid-block labels belong to the nearest edge.

**Arms (step 2).** `deployed` (served clusters), `ps_15m`, `ps_noCL` (no cannot-link),
`ps_legCL_D` (the cannot-link lifted for a same-(user, pano) pair on one leg within D m along it),
`leg_T` (complete linkage in one dimension along the leg, cut at T m) and `legA_T` (`leg_T` with
ambiguous labels moved to a neighbouring leg that already holds labels at a similar distance).
Each label maps to the nearest inventory crosswalk within 8 m; SDOT points and OSM nodes are drawn
as ±10 m segments perpendicular to the nearest street edge.

**A change of metric, stated openly.** #6117 set the adoption bar on leg-based counts
(intersections with more clusters than legs, two-leg clusters). Those counts are circular for an
arm that clusters by leg, since it can never produce a two-leg cluster, so step 2 scores every arm
against the inventories by membership instead.

## Caveats

- Figure 2's human bars omit Laurens (14 Crosswalk labels) and Newberg (22), too few to score.
- Takeaway 1 tests the along-the-leg arm with the cannot-link unchanged. With the cannot-link
  lifted within a leg as well, it still splits no less than deployed in Teaneck (23.0% vs 21.4%,
  merge 7.5% vs 3.6%) and gains under 4 points in Seattle at a higher merge rate (23.6% vs 26.7%,
  merge 12.9% vs 10.4%). These were checked in review and are not in `all`.

- Only 34% of Teaneck's Crosswalk labels match an OSM crossing, likely because OSM is incomplete
  there (not checked); an unmapped crosswalk next to a mapped one can make two crosswalks look
  like one.
- SDOT units are the layer's current crosswalks; `PLANNED` features (345) are dropped.
- The perpendicular segment through an SDOT point can pick the wrong street at an intersection.
  Matching to the nearest SDOT point instead (within 12 m) ranks the arms the same way
  (deployed 21.6% split / 6.3% merge, lifted within a leg 19.0% / 7.0%, 15 m 19.1% / 14.8%,
  along the leg 25.6% / 7.5%).
- The inventories describe today's crosswalks; the imagery is older.
- The AI figures use the labeler's placement. With the server's own placement
  (`ps_placement.label_latlng`, `ai --placement ps`) the headline holds: 92% under the server
  rule, 83% grouped per pano at 10 m, 56% with all of a pano's detections merged to one point
  (`data/results/ai_richmond_ps_placement.json`). Same-pano pairs land closer under it (median
  7.5 m vs 8.4 m; 31% vs 26% within 5 m).
- The AI labels include false positives (rated precision as sent: 0.635 on 80 Richmond cards,
  scored 2026-12-08 in the labeler's crosswalk rating pages; not committed here). The
  `ai --static-filter` option drops detections that sit at the same image position across a
  sequence; in Richmond it is wrong (17 of 29 rated static cards were crosswalks, same source),
  so the headline leaves it off. With it on: 91% under the server rule, 48% with all of a pano's
  detections merged to one point (`data/results/ai_richmond_static_filter.json`).
- Richmond's PS intersection table covers less area than the AI run: 237 usable nodes, 225 of
  them with an AI Crosswalk cluster, and only 19 with a human one, so there is no same-city human
  baseline. Clusters more than 25 m from any node are not counted at all.
- Whether OSM maps Richmond's crossings well enough to serve as an inventory for the AI run is not
  checked yet.

## Replication

```bash
pip install pandas scipy haversine matplotlib   # analysis extras, not in requirements.txt
python scripts/clustering_per_type.py all       # data/results/*.json, from the committed snapshot
python scripts/clustering_per_type.py figures   # the two figures and their CSVs, byte-identical
```

`all` reads only committed files and needs no network or GPU (about 4 minutes on a desktop CPU).

To refresh the inputs, fetch per city into `<dir>/<city>/` and run `step1`/`step2`/`ai` on them
(the subcommands read plain or gzipped files):

- `raw_<T>.csv`: `https://<city host>/v3/api/rawLabels?labelType=<T>&filetype=csv`
- `clu_<T>.csv`: `https://<city host>/v3/api/labelClusters?labelType=<T>&filetype=csv`
- `streets.geojson`: `https://<city host>/v3/api/streets?filetype=geojson`
- `int.csv`: `https://<city host>/v3/api/accessScoreIntersections?filetype=csv`
- Seattle's inventory: the `Marked_Crosswalks_CDL` FeatureServer layer
  (`https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/Marked_Crosswalks_CDL/FeatureServer/0`),
  as pulled by RampNet's `scripts/analysis/crosswalk_inventory_274/sdot_inventory.py`.
- Teaneck's inventory: Overpass,
  `[out:json][timeout:120];(way["footway"="crossing"](bbox);node["highway"="crossing"](bbox););out geom tags;`
  over the bbox 40.8589,-74.0381,40.9191,-73.9855, run as four quarter-boxes and merged (the
  whole box timed out).

T is `Crosswalk` or `NoSidewalk`; Teaneck's host is `sidewalk-teaneck.cs.washington.edu`, and
the others follow the `/v3/api/cities` list.

| Input | sha256 (of the committed `.gz`'s content) |
|---|---|
| `ai/richmond_crosswalk_results.jsonl.gz` | `83e39d1abea750de6bca93941de4e5672076f847a3a2da179014ce293d3ed857` |
| `pulls/burnaby/clu_Crosswalk.csv.gz` | `d9712c447f96aee0df2b24a18d316e4aa439275febdbec5a35fb981af19c8126` |
| `pulls/burnaby/clu_NoSidewalk.csv.gz` | `a77d88eed8a4a60ebd0f2e7a52dfa0122368ddda8d9897010c01e390575c9cfc` |
| `pulls/burnaby/int.csv.gz` | `c81873c8719fdd4f790c8c0b9bd7087f1c2f7200195f3bec97276bb60471ebf7` |
| `pulls/burnaby/raw_Crosswalk.csv.gz` | `95e56475fec5ddd12a6b8058594779b661d19a44b4d210d44cd32d8d7fc6893e` |
| `pulls/burnaby/raw_NoSidewalk.csv.gz` | `04c926f7f5ba8818105964a544ac357f877c9b891ea294222fef2f2c99c4e2fb` |
| `pulls/burnaby/streets.geojson.gz` | `e8fac52298a095332e94c19e56c77f656460b618eccdc02bd9c9210f8bb1c615` |
| `pulls/columbus-oh/clu_Crosswalk.csv.gz` | `f5b16fdc074d8841fbdef88becb27dda7b69dfa82197f3f3421421243cd2b513` |
| `pulls/columbus-oh/clu_NoSidewalk.csv.gz` | `4d10921c9ae66cfe638d32112e6a1ab76abaa65c2ff384dd1e8933586822e6ed` |
| `pulls/columbus-oh/int.csv.gz` | `a16b8cecd20665a72a61bca3d57972615363a395f1bc155758d07ea7cf14cde1` |
| `pulls/columbus-oh/raw_Crosswalk.csv.gz` | `e3769850dd0e26fe315df26d5695aa4fef1d17af1c88a263a1ad6b4d1aaec808` |
| `pulls/columbus-oh/raw_NoSidewalk.csv.gz` | `b0690e6388a25b92b0ecd877a1277be7130c5ed96d0750c58a051b58f342732d` |
| `pulls/columbus-oh/streets.geojson.gz` | `032fda32a416bcae2776213c8535afe463aabb08dd145c6d6ba7d563b0037f62` |
| `pulls/laurens-ia/clu_Crosswalk.csv.gz` | `007d11e7b684b365b9e2845aa72c0538af468b0bba1a454dd927ff0e00abe0ed` |
| `pulls/laurens-ia/clu_NoSidewalk.csv.gz` | `8bd597b6a8445f7c58d992d6a11b3805a5c6c5789608f853b624ba2b4e54c02b` |
| `pulls/laurens-ia/int.csv.gz` | `691cc89024eef8f89677b9c0f0fb9887fe78157f5af52c46a03fecf88b8bee0b` |
| `pulls/laurens-ia/raw_Crosswalk.csv.gz` | `f4bde75287d7168227570f0488fbcf0734ab6ec74a0632a008832603b69f225a` |
| `pulls/laurens-ia/raw_NoSidewalk.csv.gz` | `6245b4c80b00b131a10917510a03573d785cac5607e9eb9dcf0cef18381da2db` |
| `pulls/laurens-ia/streets.geojson.gz` | `3ee60e7e90495df5a4b50b03877f6846874dae9e3651be33897271fa86401cb3` |
| `pulls/newberg-or/clu_Crosswalk.csv.gz` | `7152e0fa352f2bcae44f02c44b625f93c97e05233f6146bbee3929ab021b5321` |
| `pulls/newberg-or/clu_NoSidewalk.csv.gz` | `ef6c9326988f0ea8eb3b06182748198b0b2520eb1174994a4a03f3301879624a` |
| `pulls/newberg-or/int.csv.gz` | `cb3ab6d541abe948e5c85ee12dd9fbe9a1e9c701472329c48ac169f774dcadb9` |
| `pulls/newberg-or/raw_Crosswalk.csv.gz` | `e269182fcdb827241b77b826e37a96ade0861fcfef8f6a0a99ea16758d56081c` |
| `pulls/newberg-or/raw_NoSidewalk.csv.gz` | `cf7a43565b12769fdf288d97dfd5c7aa46147527ccf501ff804709c8755b5465` |
| `pulls/newberg-or/streets.geojson.gz` | `0e8f83ec35d7db60db5dd23ff9867efa1564b48ba55fc8111d82efe35661aa40` |
| `pulls/oradell-nj/clu_Crosswalk.csv.gz` | `f31df535312353b6a12e1d23ff6a17aa07f4861a43dd4470f29c40a384c4e8eb` |
| `pulls/oradell-nj/clu_NoSidewalk.csv.gz` | `4c863ced531594a828b3e05841912500db3826d88cdb9c338cbb89ce9e3e9ee9` |
| `pulls/oradell-nj/int.csv.gz` | `bc3bb428f6c7be0e91e8ef5f2a387528fc46a2d952b9f9c67f84ed1fa57e2ef0` |
| `pulls/oradell-nj/raw_Crosswalk.csv.gz` | `739d1472c2e47e86fb461d9f0c94dc168c3a7cb67c7d71b5b743dc4598670591` |
| `pulls/oradell-nj/raw_NoSidewalk.csv.gz` | `20b97e75a876d8dfa167121c406157b079c8798313e005be5ba459b1b63c269f` |
| `pulls/oradell-nj/streets.geojson.gz` | `43f0a4c7cbbb3058e73275480b3dc18e7ff9322f11e6b54377f249306f81ba1f` |
| `pulls/richmond-va/int.csv.gz` | `67eacd8a073027b986b08737d4f4e1360cbe9ecfc274a8e0c859a7270a2eda73` |
| `pulls/richmond-va/streets.geojson.gz` | `a719d87701c9c54c0d08154a0a71672dcebd9c864f1085a69af071429e16f4af` |
| `pulls/seattle-wa/clu_Crosswalk.csv.gz` | `46bf2aeb2e5c6531d4a21977a957844c3dc11e7695ec4036b287a8207ca29963` |
| `pulls/seattle-wa/clu_NoSidewalk.csv.gz` | `27686480b44d4e317c79417e34e7e3cffa5983006566dd1a16a7dfd06335bae4` |
| `pulls/seattle-wa/gt_sdot.geojson.gz` | `cc06039c87a5cffc7edb2788b9fb2ef736f58ae74dc078adb75754299edeccf8` |
| `pulls/seattle-wa/int.csv.gz` | `e93a7013d513853c07b7e09f4e0b45cf423060b039ee5732cca75a2561ca0ab7` |
| `pulls/seattle-wa/raw_Crosswalk.csv.gz` | `6b15de05bb27ede40aac4e37bf92c3970b5e349a6536202588b2ee5789912ad1` |
| `pulls/seattle-wa/raw_NoSidewalk.csv.gz` | `ac78ba414b984b0d2a890b5e52b064d47f9fe365b8d56e4d3f1848ab041e7e21` |
| `pulls/seattle-wa/streets.geojson.gz` | `40a549c2db428ae159604d0aefce4a52cccdedad192391fc55b4431a917d2894` |
| `pulls/teaneck-nj/clu_Crosswalk.csv.gz` | `16ef28464e2534bc5659bd71c39fab376d260e3b0ba9e8965e71f6899e5129a7` |
| `pulls/teaneck-nj/clu_NoSidewalk.csv.gz` | `cbdb54a6e50349f819c40d48ea642c1b09a5ca381bbc62cf0716c8a8e01029dd` |
| `pulls/teaneck-nj/gt_osm.json.gz` | `30acbb7516d6ea7451712eb9114e6b4257e49957b5ff23cd3ef5f913da81d4a3` |
| `pulls/teaneck-nj/int.csv.gz` | `594bce00d568620b1b9b35fdd7f727d861ae142166e5f44771d92693cfd7dd3c` |
| `pulls/teaneck-nj/raw_Crosswalk.csv.gz` | `6f551d1297598638cf4908b1c98388082d61bdb5619a1ba418c580ce21c83dd4` |
| `pulls/teaneck-nj/raw_NoSidewalk.csv.gz` | `ed53c7d90386bd309e83eb9e45cde02a517b0246aa6737d071078b3b84f52536` |
| `pulls/teaneck-nj/streets.geojson.gz` | `b84d2e8cb2c546858629fedbdbb39f5036adfe8b50b155de2a2b576efd460f57` |

Package versions used: Python 3.12.10, numpy 2.5.0, pandas 3.0.5, scipy 1.18.0, haversine 2.9.0, matplotlib 3.11.1. `all` reproduces the result files that the #6117 comments quote, key for key.

## Where each number lives

| Number | File | Key |
|---|---|---|
| reproduction of served clusters, per city and type | `data/results/step1.json` | `<city>.<T>.reproduce_identical` vs `served_clusters` |
| intersections with more Crosswalk clusters than legs (human) | `data/results/step1.json` | `<city>.Crosswalk.share_more_than_legs` |
| same-(user, pano) pairs on the same vs different legs | `data/results/step1.json` | `<city>.Crosswalk.same_user_pano_pairs` |
| NoSidewalk labels in multi-label (user, pano) groups; clusters without the cannot-link | `data/results/step1.json` | `<city>.NoSidewalk.share_labels_in_user_pano_groups_ge2`, `no_cannot_link_clusters` |
| split, merge, B-cubed per arm | `data/results/step2_<city>.json` | `arms.<arm>` |
| split crosswalks fixed by dropping the cannot-link; those still >10 m apart | `data/results/step2_<city>.json` | `no_cannot_link_counterfactual` |
| same-(user, pano) pairs on one mapped crosswalk vs two | `data/results/step2_<city>.json` | `same_user_pano_pairs_by_unit` |
| split crosswalks holding a same-(user, pano) pair (deployed) | `data/results/step2_<city>.json` | `split_cause.deployed_with_same_user_pano_pair` of `deployed_split_units` |
| why the along-the-leg arm splits (leg keys) | `data/results/step2_<city>.json` | `split_cause.leg_8_*` |
| Seattle with nearest-point matching (caveat) | `data/results/step2_seattle.json` | `point_gt_12m` |
| AI detections per pano, pair distances, seam pairs | `data/results/ai_richmond.json` | `detections_per_pano`, `same_pano_pair_dist_quantiles`, `seam_pairs` |
| AI intersections over legs, per rule (incl. per-pano grouping) | `data/results/ai_richmond.json` | `arms.<rule>` |
| detector-free camera-position controls | `data/results/ai_richmond.json` | `arms.control_camera_panos_with_detection`, `arms.control_camera_all_panos` |
| the same share on simple intersections only | `data/results/ai_richmond.json` | `arms.<rule>.simple_nodes_share`, `simple_nodes` |
| AI detections with 0 / 2+ other panos within 5 m | `data/results/ai_richmond.json` | `other_panos_within_5m` |
| the same with PS placement / with the static filter | `data/results/ai_richmond_ps_placement.json`, `ai_richmond_static_filter.json` | `arms.<rule>` |

(Paths are relative to `docs/figures/clustering-per-type/`.)
