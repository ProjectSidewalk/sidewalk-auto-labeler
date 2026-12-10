#!/bin/bash
#SBATCH --job-name=xwalk-frozen-paint
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --constraint=a40|l40|l40s|a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_anchor_20261209/gate_frozen_stlouis_%j.log
# SW#6117 step 4 paint re-check (PLAN_v3 section 4 bar; heldout/FROZEN.md): the frozen send gate (crosswalk_gate_v1,
# repo-gate206 code) over FROZEN's re-aimed St. Louis labels (211 labels, 134 panos; write_frozen_reaimed.py).
# GSV fetched in memory as in the 12-09 St. Louis gate (job 43969890). Nothing is sent.
set -uo pipefail
W=/gscratch/makelab/jfroehli/sidewalk-auto-labeler
R=$W/repo-gate206
source "$W/miniforge3/etc/profile.d/conda.sh"
conda activate sal
export HF_HOME=/gscratch/scrubbed/jfroehli/hf HF_HUB_OFFLINE=1
SNAP=/gscratch/scrubbed/jfroehli/hf/hub/models--facebook--mask2former-swin-large-mapillary-vistas-semantic/snapshots/4772b6bf101d91f2534c106dc524d906aeb3c68a
cd "$R"
echo "repo $(git rev-parse --short HEAD); host $(hostname); $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum "$W/xwalk_anchor_20261209/frozen_stlouis_paint/results.jsonl"
python scripts/build_crosswalk_gate.py "$W/xwalk_anchor_20261209/frozen_stlouis_paint" --checkpoint "$SNAP" && echo "=== DONE $(date -u +%FT%TZ)"