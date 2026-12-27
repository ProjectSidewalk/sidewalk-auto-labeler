#!/bin/bash
#SBATCH --job-name=xw-gsv-gate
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
#SBATCH --output=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_gsv_20261208/gate_%A_%a.log
# GSV Crosswalk E1 test, Amendment 2 (2026-12-09): the merged send-gate build (labeler main, checkout repo-gate206)
# on each city's detection run, default path (GSV fetch in memory, no store, no JPEG). One city per array task.
# crosswalk_gate.json lands beside each run's results.jsonl. Nothing is sent. Resumable through the gate's cache.
set -uo pipefail
W=/gscratch/makelab/jfroehli/sidewalk-auto-labeler
R=$W/repo-gate206
CITIES=(teaneck st-louis)
CITY=${CITIES[$SLURM_ARRAY_TASK_ID]}
RUN=$W/repo-rio-linda/runs/${CITY}_gsv_xwalk
source "$W/miniforge3/etc/profile.d/conda.sh"
conda activate sal
export HF_HOME=/gscratch/scrubbed/jfroehli/hf HF_HUB_OFFLINE=1
SNAP=/gscratch/scrubbed/jfroehli/hf/hub/models--facebook--mask2former-swin-large-mapillary-vistas-semantic/snapshots/4772b6bf101d91f2534c106dc524d906aeb3c68a
cd "$R"
echo "task $SLURM_ARRAY_TASK_ID $CITY; repo $(git rev-parse --short HEAD); host $(hostname); $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum "$RUN/results.jsonl"
python scripts/build_crosswalk_gate.py "$RUN" --checkpoint "$SNAP" && echo "=== DONE $CITY $(date -u +%FT%TZ)"
