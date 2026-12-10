#!/bin/bash
# Klone (UW Hyak) view-fetch jobs for scripts/nosidewalk_laurens.py (issue #208).
# See docs/nosidewalk-laurens.md, "Replication". Usage, from a login node:
#
#   W=/gscratch/scrubbed/$USER/nosidewalk-laurens-2026-12   # code/ = a copy of this branch
#   sbatch --export=ALL,W=$W,STEP=gsv scripts/nosidewalk_laurens_klone.sh
#   sbatch --export=ALL,W=$W,STEP=mly,ENV_FILE=<a .env holding MAPILLARY_ACCESS_TOKEN> \
#       scripts/nosidewalk_laurens_klone.sh
#   # segmentation and bands: #201's script, unchanged, with this W
#   sbatch --export=ALL,W=$W,STEP=segment --gpus=1 --mem=64G scripts/nosidewalk_zeroshot_klone.sh
#   sbatch --export=ALL,W=$W,STEP=manifest scripts/nosidewalk_laurens_klone.sh
#
# The views read docs/data/nosidewalk_laurens/views_<source>.csv from $W/code and write
# $W/work/views/<source>/<view_id>.jpg plus $W/work/fetched_<source>.{jsonl,csv}.
#SBATCH --job-name=nsla
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --requeue
set -euo pipefail
: "${W:?set W}" "${STEP:?set STEP=gsv|mly|manifest}"
# Defaults: the environments of the 2026-12 run (one user's klone paths), kept as a record.
PY_NET=${PY_NET:-/gscratch/scrubbed/jfroehli/envs/nosidewalk-zs/bin/python}
export PROJ_DATA=${PROJ_DATA:-/gscratch/makelab/jonf/envs/sidewalkcv2/share/proj}
cd "$W/code"
case "$STEP" in
  gsv)
    "$PY_NET" -u scripts/nosidewalk_laurens.py views --source gsv --work "$W/work" --workers 8 ;;
  mly)
    "$PY_NET" -u scripts/nosidewalk_laurens.py views --source mly --work "$W/work" --workers 4 \
        --env-file "${ENV_FILE:?set ENV_FILE}" ;;
  manifest)
    "$PY_NET" -u scripts/nosidewalk_zeroshot.py manifest --out "$W/work/input_manifest.json" \
        "$W/work/views" "$W/work/labels" ;;
  *) echo "unknown STEP $STEP" >&2; exit 2 ;;
esac
