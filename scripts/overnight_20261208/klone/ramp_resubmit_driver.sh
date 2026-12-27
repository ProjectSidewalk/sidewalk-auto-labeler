#!/bin/bash
# Day 2 (2026-12-08): keep the vault CurbRamp job going under a 2 h limit until its log says DONE. Light login-node
# loop: one squeue per minute. Resubmits the same sbatch with --time=02:00:00 when a job ends without DONE (main.py
# resumes from already_processed.txt). At most 8 resubmits.
O=/gscratch/makelab/jfroehli/sidewalk-auto-labeler/xwalk_overnight_20261208
J=${1:-43933933}
for n in $(seq 0 8); do
  while squeue -h -j $J 2>/dev/null | grep -q .; do sleep 60; done
  st=$(sacct -j $J -X -n -o State | head -1 | tr -d ' ')
  echo "$(date -u +%FT%TZ) job $J ended: $st"
  if grep -aq "=== DONE curbramp" $O/ramp_vault_$J.log 2>/dev/null; then
    echo "$(date -u +%FT%TZ) DONE in job $J"; exit 0
  fi
  [ $n -eq 8 ] && { echo "gave up after 8 resubmits"; exit 1; }
  J=$(sbatch --parsable --time=02:00:00 $O/sal_curbramp_vault_e5_ckpt.sbatch)
  echo "$(date -u +%FT%TZ) resubmitted as $J"
done
