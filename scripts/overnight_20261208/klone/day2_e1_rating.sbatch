#!/bin/bash
#SBATCH --job-name=xw-d2-rating
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --constraint=a40|l40|l40s|a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_overnight_20261208/day2/e1_rating_%j.log
# Day 2 (2026-12-08) task 1, PROSPECTIVE FREEZE: the frozen E1 rule (Vistas classes 8+23, six views, keep iff a
# crosswalk pixel within 0.02, x wrapped) on every card of the two pending rating pages (Rio Linda strat 100,
# Richmond 90). Pixels: the labeler's own Mapillary fetch (4096x2048), fetched ahead if not already in the store.
# Nobody looks at the images or crops; the output is per-card distances only.
set -uo pipefail
WORKDIR=/gscratch/makelab/jfroehli/sidewalk-auto-labeler
O=$WORKDIR/xwalk_overnight_20261208/day2
source "$WORKDIR/miniforge3/etc/profile.d/conda.sh"
conda activate sal
export HF_HOME=/gscratch/scrubbed/jfroehli/hf HF_HUB_OFFLINE=1
echo "host $(hostname) $(date -u +%FT%TZ)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum $O/vistas_pano_gate.py $O/rating_points.csv
python -u $O/vistas_pano_gate.py --points $O/rating_points.csv \
    --store /gscratch/scrubbed/jfroehli/xwalk_day2/store_mly \
    --checkpoint /gscratch/scrubbed/jfroehli/hf/hub/models--facebook--mask2former-swin-large-mapillary-vistas-semantic/snapshots/4772b6bf101d91f2534c106dc524d906aeb3c68a \
    --fetch-mapillary $WORKDIR/repo-rio-linda --env $WORKDIR/repo-rio-linda/.env --fetch-threads 2 \
    --out $O/e1_rating --masks /gscratch/scrubbed/jfroehli/xwalk_day2/masks_rating
echo "=== DONE $(date -u +%FT%TZ)"
