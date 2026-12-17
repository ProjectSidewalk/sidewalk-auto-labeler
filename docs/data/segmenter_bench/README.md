# Segmenter bench data (issue 246, R2a)

Each `<arm>/{seattle,laurens}/` holds only what the arm changes: its `view_bands.jsonl.gz` and
`bands_meta.json` (from klone), and the scorer's outputs (`metrics.json`, `face_scores.csv`,
`gallery.csv`, `score.log`). `baseline/` holds only the two committed `metrics.json`, re-scored
through this path byte-identical.

To re-score an arm, copy the committed scorer inputs beside its files, then run the scorer:

```bash
SB=docs/data/segmenter_bench; a=eomt-cityscapes
cp -rn docs/overnight/data/nosidewalk_zeroshot/. $SB/$a/seattle/   # -n keeps the arm's files
cp -rn docs/data/nosidewalk_laurens/. $SB/$a/laurens/
python scripts/nosidewalk_zeroshot.py score --data $SB/$a/seattle --work $SB/$a/seattle \
    --sp-face ../Planning/reference/sidewalk-presence-sdot-study/results/sp_face.csv.gz
python scripts/nosidewalk_laurens.py score --data $SB/$a/laurens
```
