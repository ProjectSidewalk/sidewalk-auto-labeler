#!/bin/bash
# Klone (UW Hyak) jobs for scripts/whole_face.py (issue 246). See docs/whole-face.md.
#
# STEP=grid (CPU): extract the Mask2Former-Vistas label maps of #201 (Seattle) and #208 (Laurens)
#   from the archived input tars, then write one ground-sample grid per city.
# STEP=hgsv (CPU, network): GSV lateral views for the fresh Seattle hold-out (#201's gsv-views,
#   on docs/data/whole_face/seattle_holdout/edges.geojson).
# STEP=hsegment (GPU): segment the hold-out views (#201's settings), manifest, then its grid.
#
#   B=/gscratch/makelab/$USER/whole-face-246        # code/ = a copy of this branch
#   sbatch --export=ALL,B=$B,STEP=grid scripts/whole_face_klone.sh
#   sbatch --export=ALL,B=$B,STEP=hgsv scripts/whole_face_klone.sh
#   sbatch --export=ALL,B=$B,STEP=hsegment --gpus=1 --mem=64G scripts/whole_face_klone.sh
#
# Outputs: $B/grid_{seattle,laurens,holdout}.npz and $B/holdout/work/ (views, labels, manifests).
#SBATCH --job-name=wholeface
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --requeue
set -euo pipefail
: "${B:?set B}"
STEP=${STEP:-grid}
# #201's environments (docs/overnight/nosidewalk_zeroshot.md); set your own if not this user.
PY=${PY:-/gscratch/makelab/jonf/envs/sidewalkcv2/bin/python}
PY_NET=${PY_NET:-/gscratch/scrubbed/jfroehli/envs/nosidewalk-zs/bin/python}
export HF_HOME=${HF_HOME:-/gscratch/scrubbed/$USER/hf}
export PROJ_DATA=${PROJ_DATA:-/gscratch/makelab/jonf/envs/sidewalkcv2/share/proj}
ARCH=${ARCH:-/gscratch/makelab/$USER/archive_nosidewalk_2026-12-keep}
H=$B/holdout/work
cd "$B"
case "$STEP" in
  grid)
    for pair in "seattle nszs_inputs_2026-11.tar nosidewalk-zeroshot-2026-11" \
                "laurens nslaurens_inputs_2026-12.tar nosidewalk-laurens-2026-12"; do
      set -- $pair
      city=$1; tar=$2; top=$3
      if [ ! -f "labels_$city/.done" ]; then
        mkdir -p "x_$city"
        tar -xf "$ARCH/$tar" -C "x_$city" "$top/work/labels"
        rm -rf "labels_$city"
        mv "x_$city/$top/work/labels" "labels_$city"
        rm -rf "x_$city"
        touch "labels_$city/.done"
      fi
      "$PY" -u code/scripts/whole_face.py grid --labels "labels_$city" --out "grid_$city.npz"
    done
    sha256sum grid_seattle.npz grid_laurens.npz ;;
  hgsv)
    mkdir -p "$H"
    cd code
    "$PY_NET" -u scripts/nosidewalk_zeroshot.py gsv-views --work "$H" --workers 8 \
        --edges docs/data/whole_face/seattle_holdout/edges.geojson ;;
  hsegment)
    cd code
    find "$H/views" -name '._*' -delete
    "$PY" -u scripts/footway_segmentation.py segment --in "$H/views" --out "$H/labels" \
        --fp16 --batch-size 4 \
        --note "whole_face Seattle hold-out lateral views (90 deg FOV, pitch -30, 1024 px)"
    "$PY" -u scripts/nosidewalk_zeroshot.py bands --work "$H"
    "$PY" -u scripts/nosidewalk_zeroshot.py manifest --out "$H/input_manifest.json" "$H/views" "$H/labels"
    "$PY" -u scripts/whole_face.py grid --labels "$H/labels" --out "$B/grid_holdout.npz"
    sha256sum "$B/grid_holdout.npz" ;;
  *) echo "unknown STEP $STEP" >&2; exit 2 ;;
esac
