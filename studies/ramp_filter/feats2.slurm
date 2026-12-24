#!/bin/bash
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=rf_feat
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=g3110
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/ramp-filter/logs/feat_%A_%a.log
set -euo pipefail
O=/gscratch/scrubbed/jfroehli/overnight_1223; W=$O/ramp-filter
source $O/openrig/repo/scripts/openrig/local_env.sh
cd $O/openrig/repo
"$PY" -u $W/code/feats2.py --points $W/$POINTS --out $W/$OUT --dav2 $O/openrig/Depth-Anything-V2 \
   --ckpt /gscratch/scrubbed/jfroehli/mono-depth-265/ckpt/depth_anything_v2_metric_vkitti_vitb.pth \
   --dino $(ls -d /gscratch/makelab/jfroehli/hf_cache/hub/models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/* | head -1) \
   --shard $SLURM_ARRAY_TASK_ID --n $SLURM_ARRAY_TASK_COUNT
