#!/bin/bash
# GSV Crosswalk E1 test (2026-12-08): keep a 2 h array job going until every task's log says "=== DONE". Light
# login-node loop (one squeue per minute). When the job leaves the queue, the tasks whose logs lack DONE are
# resubmitted with --array=<those tasks> (the work resumes from where it stopped). At most 6 rounds.
# Usage: nohup bash resubmit_driver.sh <sbatch file> <job id> <log prefix, e.g. detect> <n tasks> > driver.log 2>&1 &
O=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_gsv_20261208
SB=$1; J=$2; P=$3; N=$4
for round in $(seq 0 6); do
  while squeue -h -j "$J" 2>/dev/null | grep -q .; do sleep 60; done
  todo=()
  for t in $(seq 0 $((N - 1))); do
    grep -aqs "=== DONE" $O/${P}_*_${t}.log || todo+=("$t")
  done
  echo "$(date -u +%FT%TZ) job $J left the queue; not done: ${todo[*]:-none}"
  [ ${#todo[@]} -eq 0 ] && { echo "ALL DONE"; exit 0; }
  [ "$round" -eq 6 ] && { echo "gave up after 6 rounds"; exit 1; }
  J=$(sbatch --parsable --array=$(IFS=,; echo "${todo[*]}") "$SB")
  echo "$(date -u +%FT%TZ) resubmitted tasks ${todo[*]} as $J"
done
