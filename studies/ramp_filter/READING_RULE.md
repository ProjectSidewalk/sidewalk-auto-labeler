# How the blind cause deck is read (written before any card was opened)

Reader: Claude Opus 5.6 (claude-opus-5-6). Opinions, never ground truth and never training labels.
The card shows the production crop (about 6 m to each side of the point), with a red ring at the point, and a number.

One code per card, judged at the ring:
- `R` a built curb ramp (cut or lowered section, flares, tactile panel) at the ring
- `S` a rolled, sloped or mountable curb: a low continuous curved face with no separate cut section
- `D` a driveway, alley or garage apron
- `N` a ramp is visible in the crop but clearly not at the ring (placement)
- `C` plain vertical curb, flat pavement, road, grass, wall
- `V` vehicle, camera rig, person or object
- `U` cannot tell

Gate for the reading: on Rio Linda's cards, `S` against everything else, balanced accuracy for the 20 rolled corners
against the 15 other false detections plus 40 true ramps must be >= 0.75. `U` counts as not `S`.
Estimate: share of `S` among the "ps" and "ai" cards, times the number of such points available, with a Wilson interval.
