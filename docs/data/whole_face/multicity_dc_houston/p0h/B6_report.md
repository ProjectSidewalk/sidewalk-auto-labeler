# Houston B6: P0-H report to Jon (issue 246), 2026-12-20

B2 was ratified as run on 2026-12-20 (`B2_ratification.md`), after which the P0-H results were unsealed into
`results/`. The run was `gis_face_truth.py p0h --frozen` at 02e2b83, on klone node n3030, 2026-12-19. The faces table
is `results/p0h_faces.csv.gz` (sha256 fd1787ef…). Inputs are archived at
`/gscratch/makelab/jonf/archives/wf-houston-p0h-2026-12-18.tar` (sha ecc2820c…).

**Bottom line:** route **H-L18** (HGAC 2018 alone) is in force in region 10, the only active PS region. The D1
trigger is **met**: 584 eligible, in-scope, city-maintained full-absent faces lie outside QC, against a bar of 450.
Under the plan, the next steps are the D1 email (draft below) and the G4 coverage check.

## Frame and QC
- Frame: 1,156 streets (130.8 km), all in region 10. The streets split as QC-a 95, QC-b 90 and study 971.
- Density terciles, item 5: cuts at 13.7 and 16.4. By tercile, the frame has low 214 streets, mid 244 and high 698.
  The PS frame is mostly dense.

## Item 1: HPW 2022 line coverage
Only 157 of the 1,156 kept edges (13.6%) carry any HPW 2022 line. HPW did not drive most of the region.

## Item 2: two-way recall, per region (present = built_frac ≥ 0.9)
| region | faces | HPW present | HGAC present | both | (a) P(HGAC \| HPW), Wilson 95% | (b) P(HPW \| HGAC), Wilson 95% | route |
|---|---|---|---|---|---|---|---|
| 10 | 2,312 | 165 | 1,117 | 153 | **0.927** [0.877, 0.958] | 0.137 [0.118, 0.158] | **H-L18** ((a) only) |

- (a) clears 0.85 and (b) fails. HGAC holds almost everything HPW holds, but HPW lacks most of HGAC, so HPW cannot
  supply absent evidence. H-L needs both checks to pass and is therefore not available.
- The non-binding 1 km grid diagnostic shows a consistent picture. In the 7 cells with enough faces, (a) runs from
  0.85 to 0.96 and (b) from 0.08 to 0.44. No cell suggests a different route.

## Item 3: QC-a sizing under H-L18
QC-a holds 53 full-absent faces, 88 full-present faces, 49 partial faces and **28 S_D-type faces** (≥ 8 needed). So
G5's S_D slot keeps its full size.

## Item 6 and the D1 trigger: faces outside QC
| route | full absent | full present | partial | unknown | changed | D1 (≥ 450 full absent) |
|---|---|---|---|---|---|---|
| **H-L18 (in force)** | **584** | 945 | 401 | 12 | n/a | **met** |
| H-T (hypothetical, 2018↔2022 change rule as a stand-in for trajectories) | 574 | 122 | 13 | 14 | 1,219 | met (upper bound only) |
| H-D (discordant only) | 12 | 12 | n/a | n/a | n/a | not met |

- H-T's 1,219 changed faces are mostly HPW's undriven extent. They are not evidence of construction. This is why the
  plan treats H-T as hypothetical until real van trajectories exist.
- Under H-D, only 12 S_D streets lie outside QC, far below the 100 the plan needs for H-D. So H-D is not a viable
  fallback in this region.

## Gap-bridging sensitivity (QC-a, 0 m and 15 m against the 2.1 rule)
- Under H-L18, no face changes class at either 0 m or 15 m, in full absent (n = 53) or in full present (n = 88).
- Under H-L, H-T and H-D22, 2 of 18 or 19 full-present faces change at 0 m (10.5–11.1%), just over the 10% line.
  These are tiny counts on routes not in force, and they are reported only.
- 29 faces had a far curb under HPW 2022.

## What G3 still needs (none of this is done yet)
1. **Coverage (G4, §4.1):** at least 300 GSV-covered full-absent faces outside QC. The plan's 65% coverage
   heuristic gives 584 × 0.65 ≈ 380, but the real number comes from the streetscape-tracker proxy (G4a is calibrated
   on Seattle first).
   - Under H-L18 the pano window is 2018-01 to 2020-12 (§4.2), so in-window historical retention also matters.
2. **G5:** your blind audit of Houston, at the stricter bar for H-L18 (≤ 1 of 16 flip + part on random full-absent
   faces).
3. **D1 email:** the plan says to send it when P0-H is favourable. Under H-L18 the 450 bar is already met, so the
   email improves the truth (2022 surveyed extent, H-T) rather than rescuing the city. My reading (not put to Neon)
   is that it is still worth one email.

## D1 email draft (Jon to send; nothing has been sent)
> **To:** Houston Public Works, Sidewalk Program / GIS (or HITS/DTS GIS)
> **Subject:** Request: 2022 sidewalk-inventory survey extent (van trajectories) for research use
>
> Hello,
>
> I lead the Makeability Lab at the University of Washington, where we build Project Sidewalk, an open tool for
> mapping sidewalk accessibility. We are evaluating automated sidewalk-presence detection in Houston using the
> City's public Sidewalks layers (the 2022 HPW inventory and the 2018 H-GAC layer). Thank you for publishing them.
>
> To interpret the 2022 layer correctly, we need to know where the survey vehicle actually drove. Without that, we
> cannot tell a street with no sidewalk apart from a street that was not surveyed. Would you be able to share the 2022
> survey extent: the van GPS trajectories, or a list or map of the street segments surveyed? Any format works
> (shapefile, GeoJSON, CSV). Our immediate interest is the Washington Avenue / Memorial Park area.
>
> We would use it only for research, cite the City in any publication, and share our results back with you.
>
> Many thanks,
> Jon Froehlich
> Professor, Paul G. Allen School of Computer Science & Engineering, University of Washington

## Archive
The raw pulls are in the klone tar above. The copy to makelab2 waits on your permission for that write.
