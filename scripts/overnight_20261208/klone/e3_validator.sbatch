#!/bin/bash
#SBATCH --job-name=xw-e3-validator
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --constraint=a40|l40|l40s|a100|h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_overnight_20261208/e3_validator_%j.log
# Overnight 2026-12-08 E3: round-3 Crosswalk validator on the propose-then-verify candidates (Juneau recall285
# panos): s4 peaks 0.10-0.23 plus segmenter points s4 missed. Same path as the 11-17 Juneau validator run
# (validator_xwalk_juneau/xwalk_juneau.slurm): ai_labels_eval_strpano.py crops (author=ai -> coord_frame rig,
# Depth Anything V2 crop size) then score at revision b8498b82eb.
set -uo pipefail
V=/gscratch/scrubbed/jfroehli/validator_xwalk_juneau
O=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_overnight_20261208
S=/gscratch/scrubbed/jfroehli/xwalk_overnight_20261208/e3_validator
REPO=/gscratch/makelab/jfroehli/sidewalk-validator-ai
mkdir -p $S
module load conda
eval "$(conda shell.bash hook)"
conda activate /gscratch/makelab/jfroehli/envs/sidewalk-validator-ai
export HF_HOME=$V/hf HF_HUB_OFFLINE=1
cd $REPO || exit 1
echo "repo $(git rev-parse HEAD) host $(hostname) $(date -u +%FT%TZ)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum $O/e3_validator_labels.csv $V/ai_labels_eval_strpano.py
python -u $V/ai_labels_eval_strpano.py crops --labels $O/e3_validator_labels.csv \
    --pano-store $V/stage --out $S || exit 1
python -u $V/ai_labels_eval_strpano.py score --manifest $S/manifest.csv \
    --checkpoint projectsidewalk/sidewalk-validator-ai-crosswalk --revision b8498b82ebeb6a4b69bfa1c2a1193a868fc97810 \
    --out $S/predictions_r3.csv || exit 1
cp $S/predictions_r3.csv $S/manifest.csv $O/ 2>/dev/null; cp $S/predictions_r3.csv $O/e3_predictions_r3.csv
echo "=== DONE $(date -u +%FT%TZ)"
