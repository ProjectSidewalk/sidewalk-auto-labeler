# C1 schema parity: DC Planimetrics 2019 / 2021 / 2023 (issue 246, build plan C1)

Pulled 2026-12-18 by `gis_face_truth.py planimetrics` (klone job 44370320); per-layer counts, fields, coded domains and
pull manifests are in `planimetrics.json`. Layer ids 7 / 10 / 11 and geometry (polygon, EPSG:26985) match in all
three vintages; no null geometries; no FEATURECODE value outside its domain.

| layer | difference | mapping (by hand) |
|---|---|---|
| Roads (10) | FEATURECODE 1093 HIDDEN INTERSECTION is in the 2021 and 2023 domains, not 2019 | None needed. 1093 has 0 features in 2019 and 2021 and 16 in 2023; the carriageway set (1050, 1090, 1091, 1093) is applied unchanged to every vintage, so 2019 simply has no 1093 parts. |
| Obstructed (7) | CAPTUREACTION domain only in 2023 | Not used. |
| Sidewalks (11) | none | — |

Notes for the ray-caster:
- Obstructed Areas carry one code (10000) in every vintage, so shadow, canopy and lean are not distinguishable; the
  layer is small (473 / 109 / 303 polygons), so the obstruction rules touch few stations.
- Sidewalks 1483 (crosswalk) is not a sidewalk code and is not used; 1482 (stairs) enters only the stairs sensitivity run.
