#!/bin/bash
#SBATCH --job-name=sal-ramp-vault
#SBATCH --account=makelab
#SBATCH --partition=ckpt-g2
#SBATCH --gpus=l40s:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_overnight_20261208/ramp_vault_%j.log
# Overnight 2026-12-08, E5 "if time": CurbRamp (default RampNet model) on the same two vault cores.
# Submitted with --dependency=afterany:<crosswalk job> so the two never hit Mapillary at once.
# Detection only; nothing is sent. Vault: counts only.
set -euo pipefail
WORKDIR=/gscratch/makelab/jfroehli/sidewalk-auto-labeler
OUT=$WORKDIR/xwalk_overnight_20261208
export HF_HOME=$WORKDIR/hf_home
export HF_HUB_OFFLINE=1
source "$WORKDIR/miniforge3/etc/profile.d/conda.sh"
conda activate sal
cd "$WORKDIR/repo-rio-linda"
echo "repo-rio-linda at $(git rev-parse --short HEAD); host $(hostname); $(date -u +%FT%TZ)"
sha256sum $OUT/honolulu_core_2026-12.geojson $OUT/delavan_core_2026-12.geojson $OUT/petersburg_core_2026-12.geojson
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for city in honolulu_core delavan_core petersburg_core; do
  echo "=== ${city} CurbRamp ($(date -u +%FT%TZ))"
  python main.py $OUT/${city}_2026-12.geojson --name ${city} --source mapillary
done
echo "=== DONE curbramp $(date -u +%FT%TZ)"
