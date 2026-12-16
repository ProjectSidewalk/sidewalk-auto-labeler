# SurfaceProblem and Obstacle supervision census (issue 246, R0)

**Issue:** [#246](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/246), step R0.
**Code:** `scripts/surface_census.py`.
**Data:** `docs/data/surface_census/` (aggregates only; the per-label slim CSV stays on klone with the pull).
**Pulled:** 2026-12-16, every deployment's `/v3/api/rawLabels` for both types (`utm_source=team`). Three pulls came
back with zero features and were refused rather than cached: `evansdale-ia` (both types) and `juneau-ak`
(SurfaceProblem). See `fetch_status.json`.

## How the census counts

- **Status** is the human majority (`agree_rate.human_status`): votes by people other than the labeler, AI
  validator votes excluded. Labels placed by the SidewalkAI account would count as `ai`; this pull had none of
  either type.
- **Range** is a flat-ground raycast of the label's `pano_y` at 2.6 m, with no pose applied. On GSV, human labels
  sit in a slightly different frame from the image (#113), so read the bins as approximate, ±a bin near their
  edges.
- **Keys:** every label is keyed on `city:label_id`, and the report refuses duplicates.

## Results

| | agreed | disagreed | unvalidated |
|---|---|---|---|
| SurfaceProblem | **108,352** | 23,476 | 109,388 |
| Obstacle | **59,510** | 22,455 | 131,526 |

**SurfaceProblem, agreed, by flat range.** 0–5 m 10,166; 5–8 m 37,527; 8–12 m 40,162; 12–20 m 17,146; 20+ m 3,259.
So **47,693 agreed labels lie within 8 m**, the near band where localized defects can be resolved at all.

**By severity, agreed.**
- SurfaceProblem: 1 → 49,334; 2 → 33,449; 3 → 21,697. That makes **55,146 at severity 2–3**.
- Obstacle: 1 → 13,357; 2 → 17,566; 3 → 25,289.

**Top tags on agreed SurfaceProblem labels.**

| tag | agreed labels |
|---|---|
| cracks | 39,768 |
| grass | 32,162 |
| uneven/slanted | 17,841 |
| bumpy | 16,839 |
| narrow sidewalk | 13,487 |
| height difference | 11,100 |
| very broken | 8,151 |
| utility panel | 7,252 |
| sand/gravel | 3,113 |
| brick/cobblestone | 2,335 |

`grass`, `sand/gravel`, `very broken` and `brick/cobblestone` are the extent/material regime in #246's split. Together
they carry about 46k tag uses, so that regime does not lack supervision.

**Cities.** 55 deployments have at least one agreed label of each type. For SurfaceProblem, 31 have ≥ 300 agreed
labels; for Obstacle, 21 do.

**Image source.** Nearly all supervision is GSV.
- SurfaceProblem agreed: GSV 108,149; infra3d 140; Mapillary 35; Panoramax 28.
- Unvalidated Mapillary SurfaceProblem labels number 1,136.

Training on open imagery is therefore a transfer problem: almost none of the labels sit on Mapillary or Panoramax
panos.

## Reading against #246's gates

- **R1's training gate** is `N_eff ≥ 3k across ≥ 8 cities`, where `N_eff = N_agree·p_agree + N_unval·p_unval`. Even if
  only 10% of agreed labels survive the PI's audit, that is about 10.8k. The binding question for R1 is therefore
  **visibility and resolution, not label volume**.
- **R1's sample can be drawn** from these tables. Stratify by city (the 31 with ≥ 300), range bin, severity, tag
  regime and vote state.
- **Open-imagery evaluation needs its own GT.** The ~60 agreed Mapillary and Panoramax SurfaceProblem labels are too
  few to score a transfer. R7's open-imagery arm must be PI-rated, as #246 already plans.

## Draft rubric for the PI (R0's second deliverable; to be decided by the PI, not here)

1. **Unpaved SurfaceProblem vs NoSidewalk.** A draft rule: if a **continuous, formed walkway** (paved, or a
   deliberately laid gravel or brick path) exists and part of it is grass-, dirt- or gravel-covered, that part is a
   SurfaceProblem (`grass` / `sand/gravel`). If no formed walkway exists along that stretch (a worn path through a
   lawn or shoulder), it is NoSidewalk. A worn path that runs between two formed segments is the ambiguous case;
   the draft calls it SurfaceProblem with severity 3.
2. **Severity 1 vs 2–3.** A draft rule: severity 1 = noticeable but passable with no change of path or speed
   (hairline or flat cracks, mild bumpiness). Severity 2 = slows a wheelchair user or needs care (a visible lip,
   broken slab edges, a short grass patch). Severity 3 = blocks or forces a detour or step (a heave with a
   lip of about 2 cm or more, missing pavement, a full-width unpaved stretch).
