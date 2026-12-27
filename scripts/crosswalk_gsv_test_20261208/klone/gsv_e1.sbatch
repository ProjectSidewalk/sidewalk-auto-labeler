#!/bin/bash
#SBATCH --job-name=xw-gsv-e1
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --constraint=a40|l40|l40s|a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --array=0-3
#SBATCH --output=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_gsv_20261208/e1_%A_%a.log
# SUPERSEDED, NOT USED for any reported number: Amendment 2 replaced this job with klone/gsv_gate.sbatch
# (the merged scripts/build_crosswalk_gate.py). Kept as the record of the original plan.
# GSV Crosswalk E1 test (2026-12-08; PREREGISTRATION.md sections 2 and 4): the frozen E1 rule (Vistas classes 8+23,
# six views pitched -30 deg, keep iff a crosswalk pixel within 0.02, x wrapped, revision 4772b6bf) on every sendable
# s4 label of the St. Louis and Teaneck runs. Pixels: the labeler's own GSV fetch (4096x2048), fetched ahead into the
# store. Nobody looks at the images; the output is per-point distances only. Resumable: a pano with a JSON is skipped.
set -uo pipefail
WORKDIR=/gscratch/makelab/jfroehli/sidewalk-auto-labeler
O=$WORKDIR/xwalk_gsv_20261208
source "$WORKDIR/miniforge3/etc/profile.d/conda.sh"
conda activate sal
export HF_HOME=/gscratch/scrubbed/jfroehli/hf HF_HUB_OFFLINE=1
echo "host $(hostname) task ${SLURM_ARRAY_TASK_ID} $(date -u +%FT%TZ)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum $O/vistas_pano_gate.py $O/gsv_points.csv
python -u $O/vistas_pano_gate.py --points $O/gsv_points.csv --shard ${SLURM_ARRAY_TASK_ID}/4 \
    --store /gscratch/scrubbed/jfroehli/xwalk_gsv/store_gsv \
    --checkpoint /gscratch/scrubbed/jfroehli/hf/hub/models--facebook--mask2former-swin-large-mapillary-vistas-semantic/snapshots/4772b6bf101d91f2534c106dc524d906aeb3c68a \
    --fetch-gsv $WORKDIR/repo-rio-linda --fetch-threads 3 \
    --out $O/e1_gsv --masks /gscratch/scrubbed/jfroehli/xwalk_gsv/masks
echo "=== DONE $(date -u +%FT%TZ)"
