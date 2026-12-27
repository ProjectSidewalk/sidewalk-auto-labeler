#!/bin/bash
#SBATCH --job-name=sal-xwalk-vault
#SBATCH --account=makelab
#SBATCH --partition=ckpt-g2
#SBATCH --gpus=l40s:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_overnight_20261208/xwalk_vault_%j.log
# Overnight 2026-12-08, experiment E5 (unseen-rig VAULT): crosswalk_s4 on new Mapillary cores. VAULT = honolulu_core
# (hmhtb) + delavan_core (GIS_ISG, FLIR Ladybug, Delavan WI). petersburg_core runs third and is NOT vault: its
# TimmonsPavement and vukmercd23 rigs already appear in the 12-07 Richmond run.
# Honolulu HI (hmhtb rig, camera make/model "none", 3840-5760 px) and Petersburg VA (TimmonsPavement,
# make/model "none", 12288 px). Areas = densest 2 km square of the uploader's 360 street-walk samples.
# VAULT: counts and aggregates only; nobody looks at crops; nothing is tuned on these.
# Detection only; nothing is sent to PS from here. Resumable: requeue skips already_processed.txt.
set -euo pipefail
WORKDIR=/gscratch/makelab/jfroehli/sidewalk-auto-labeler
OUT=$WORKDIR/xwalk_overnight_20261208
CKPT=/gscratch/makelab/jonf/crosswalk274/v4_s1/final_step_1000.pth   # crosswalk_s4
export HF_HOME=$WORKDIR/hf_home
export HF_HUB_OFFLINE=1
source "$WORKDIR/miniforge3/etc/profile.d/conda.sh"
conda activate sal
cd "$WORKDIR/repo-rio-linda"
echo "repo-rio-linda at $(git rev-parse --short HEAD); host $(hostname); $(date -u +%FT%TZ)"
sha256sum $OUT/honolulu_core_2026-12.geojson $OUT/delavan_core_2026-12.geojson $OUT/petersburg_core_2026-12.geojson "$CKPT"
python -c "import requests; requests.get('https://graph.mapillary.com', timeout=10); print('network OK')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for city in honolulu_core delavan_core petersburg_core; do
  echo "=== ${city}_crosswalk ($(date -u +%FT%TZ))"
  python main.py $OUT/${city}_2026-12.geojson --name ${city}_crosswalk --source mapillary \
      --types Crosswalk --crosswalk-checkpoint "$CKPT"
done
echo "=== DONE crosswalk $(date -u +%FT%TZ)"
