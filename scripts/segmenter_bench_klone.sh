#!/bin/bash
# Klone (UW Hyak) job for scripts/segmenter_bench.py (issue 246, R2a). See docs/segmenter-bench.md.
# One GPU job per arm: native label maps for the Seattle (#201) and Laurens (#208) views, then the
# remap(s) to Vistas ids and nosidewalk_zeroshot.py's own `bands` step. Usage, from a login node:
#
#   B=/gscratch/scrubbed/$USER/segmenter-bench-2026-12          # code/ = a copy of this branch
#   sbatch --export=ALL,B=$B,ARM=eomt-dinov3-ade scripts/segmenter_bench_klone.sh
#   sbatch --export=ALL,B=$B,ARM=eomt-dinov3-ade,LIMIT=8 scripts/segmenter_bench_klone.sh  # smoke
#
# Inputs default to the two studies' work dirs (override SEA_VIEWS / LAU_VIEWS). Outputs:
#   $B/<arm>/<city>/native/            native label maps + native_manifest.json
#   $B/<map>/<city>/work/labels/       Vistas-id maps + segment_manifest.json
#   $B/<map>/<city>/work/view_bands.jsonl, bands_meta.json   (copy these two to the Mac to score)
#SBATCH --job-name=segbench
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --requeue
set -euo pipefail
: "${B:?set B}" "${ARM:?set ARM}"
PY_GPU=${PY_GPU:-/gscratch/makelab/jonf/envs/sidewalkcv2/bin/python}
export HF_HOME=${HF_HOME:-/gscratch/scrubbed/$USER/hf}
# HF_HOME moves the cache to scratch, and with it the default token location; the gated SAM 3
# arm needs the token from the usual place (never copy it into scratch, which other jobs read).
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
SEA_VIEWS=${SEA_VIEWS:-/gscratch/scrubbed/$USER/nosidewalk-zeroshot-2026-11/work/views}
LAU_VIEWS=${LAU_VIEWS:-/gscratch/scrubbed/$USER/nosidewalk-laurens-2026-12/work/views}
LIMIT=${LIMIT:-0}
BATCH=${BATCH:-4}     # OneFormer Swin-L needs BATCH=1 on an 11 GB card (OOM at 4 on a 2080 Ti)
case "$ARM" in
  eomt-dinov3-ade) MAPS="eomt-dinov3-ade eomt-dinov3-ade-paths" ;;
  *) MAPS="$ARM" ;;
esac
cd "$B/code"
nvidia-smi --query-gpu=name --format=csv,noheader
for city in seattle laurens; do
  if [ "$city" = seattle ]; then V=$SEA_VIEWS; else V=$LAU_VIEWS; fi
  find "$V" -name '._*' -delete
  N="$B/$ARM/$city/native"
  "$PY_GPU" -u scripts/segmenter_bench.py segment --arm "$ARM" --in "$V" --out "$N" --limit "$LIMIT" --batch-size "$BATCH"
  for map in $MAPS; do
    Wk="$B/$map/$city/work"
    "$PY_GPU" -u scripts/segmenter_bench.py remap --map "$map" --in "$N" --out "$Wk/labels"
    "$PY_GPU" -u scripts/nosidewalk_zeroshot.py bands --work "$Wk"
  done
done
