#!/bin/bash
#SBATCH --job-name=xw-gsv-detect
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --constraint=a40|l40|l40s|a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --array=0-1
#SBATCH --output=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_gsv_20261208/detect_%A_%a.log
# GSV Crosswalk E1 test (2026-12-08; docs/crosswalk_gsv_test_20261208/PREREGISTRATION.md, section 2): crosswalk_s4 on
# the pre-registered St. Louis and Teaneck areas, GSV (the default source), one city per array task. Detection only;
# nothing is sent anywhere. Resumable: a requeue or resubmit skips already_processed.txt.
set -euo pipefail
WORKDIR=/gscratch/makelab/jfroehli/sidewalk-auto-labeler
O=$WORKDIR/xwalk_gsv_20261208
CKPT=/gscratch/makelab/jonf/crosswalk274/v4_s1/final_step_1000.pth   # crosswalk_s4, sha256 ebad379b...
CITIES=(teaneck st-louis)
CITY=${CITIES[$SLURM_ARRAY_TASK_ID]}
export HF_HOME=$WORKDIR/hf_home HF_HUB_OFFLINE=1
source "$WORKDIR/miniforge3/etc/profile.d/conda.sh"
conda activate sal
cd "$WORKDIR/repo-rio-linda"
echo "task $SLURM_ARRAY_TASK_ID $CITY; repo at $(git rev-parse --short HEAD); host $(hostname); $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum "$O/${CITY}_gsv_xwalk_2026-12.geojson" "$CKPT"
python main.py "$O/${CITY}_gsv_xwalk_2026-12.geojson" --name "${CITY}_gsv_xwalk" \
    --types Crosswalk --crosswalk-checkpoint "$CKPT"
echo "=== DONE $CITY $(date -u +%FT%TZ)"
