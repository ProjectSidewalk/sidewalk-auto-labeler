#!/bin/bash
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=rf_dev
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/ramp-filter/logs/dev_%j.log
set -euo pipefail
O=/gscratch/scrubbed/jfroehli/overnight_1223; W=$O/ramp-filter
source $O/openrig/repo/scripts/openrig/local_env.sh
export OMP_NUM_THREADS=16
cd $W/code; "$PY" -u ${SCRIPT:-dev2.py} $W $W/cand/rel $W/cand/s1
echo FINISHED
