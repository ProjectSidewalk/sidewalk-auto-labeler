#!/bin/bash
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=rf_det
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=g3110
#SBATCH --constraint=l40s|l40|a40|a100|h200
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/ramp-filter/logs/det_%A_%a.log
set -euo pipefail
O=/gscratch/scrubbed/jfroehli/overnight_1223; W=$O/ramp-filter
source $O/openrig/repo/scripts/openrig/local_env.sh
cd $O/openrig/repo
"$PY" -u $W/code/detect.py --panos $W/${LIST:-panos.csv} --rel /gscratch/scrubbed/jfroehli/aug82/released_rampnet_state_dict.pth \
   --s1 $O/openrig/init/dinov3_s1.pth --out $W/${OUT:-peaks} --shard $SLURM_ARRAY_TASK_ID --n $SLURM_ARRAY_TASK_COUNT
