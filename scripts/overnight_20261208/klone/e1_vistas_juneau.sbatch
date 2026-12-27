#!/bin/bash
#SBATCH --job-name=xw-e1-vistas
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --constraint=a40|l40|l40s|a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_overnight_20261208/e1_vistas_%j.log
# Overnight 2026-12-08 E1: Vistas Mask2Former crosswalk mask on the 1,400 Juneau panos that carry a sent s4
# label, a RampNet recall mark or an s4 stored peak >= 0.10. Pixels = klone scratch copy of the PS store.
set -uo pipefail
WORKDIR=/gscratch/makelab/jfroehli/sidewalk-auto-labeler
O=$WORKDIR/xwalk_overnight_20261208
source "$WORKDIR/miniforge3/etc/profile.d/conda.sh"
conda activate sal
export HF_HOME=/gscratch/scrubbed/jfroehli/hf HF_HUB_OFFLINE=1
echo "host $(hostname) $(date -u +%FT%TZ)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum $O/vistas_pano_gate.py $O/e1_points_juneau.csv
python -u $O/vistas_pano_gate.py --points $O/e1_points_juneau.csv \
    --store /gscratch/scrubbed/jfroehli/juneau_store_xwalk/juneau-ak \
    --checkpoint /gscratch/scrubbed/jfroehli/hf/hub/models--facebook--mask2former-swin-large-mapillary-vistas-semantic/snapshots/4772b6bf101d91f2534c106dc524d906aeb3c68a \
    --out $O/e1_juneau --masks /gscratch/scrubbed/jfroehli/xwalk_overnight_20261208/e1_masks_juneau
echo "=== DONE $(date -u +%FT%TZ)"
