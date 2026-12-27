#!/bin/bash
#SBATCH --job-name=xw-d2-city
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --constraint=a40|l40|l40s|a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --array=0-7
#SBATCH --output=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_overnight_20261208/day2/e1_city_%A_%a.log
# Day 2 (2026-12-08) task 2: the frozen E1 rule on every sendable s4 Crosswalk label (>= 0.23, rig mask, 5.625 deg
# range gate) of Rio Linda, Richmond, Honolulu, Delavan and Petersburg: 72,474 labels on 24,578 panos, 8 shards.
# Counts and aggregates only; nobody looks at images or crops. Mapillary fetch: 1 thread per shard, each at most one
# Graph call per second (8 shards -> at most ~8/s). Resumable: a pano with a JSON is skipped on requeue.
set -uo pipefail
WORKDIR=/gscratch/makelab/jfroehli/sidewalk-auto-labeler
O=$WORKDIR/xwalk_overnight_20261208/day2
source "$WORKDIR/miniforge3/etc/profile.d/conda.sh"
conda activate sal
export HF_HOME=/gscratch/scrubbed/jfroehli/hf HF_HUB_OFFLINE=1
echo "host $(hostname) task ${SLURM_ARRAY_TASK_ID} $(date -u +%FT%TZ)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum $O/vistas_pano_gate.py $O/city_points_all.csv
python -u $O/vistas_pano_gate.py --points $O/city_points_all.csv --shard ${SLURM_ARRAY_TASK_ID}/8 \
    --store /gscratch/scrubbed/jfroehli/xwalk_day2/store_mly \
    --checkpoint /gscratch/scrubbed/jfroehli/hf/hub/models--facebook--mask2former-swin-large-mapillary-vistas-semantic/snapshots/4772b6bf101d91f2534c106dc524d906aeb3c68a \
    --fetch-mapillary $WORKDIR/repo-rio-linda --env $WORKDIR/repo-rio-linda/.env --fetch-threads 1 \
    --out $O/e1_city --masks /gscratch/scrubbed/jfroehli/xwalk_day2/masks_city
echo "=== DONE $(date -u +%FT%TZ)"
