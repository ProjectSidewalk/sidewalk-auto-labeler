#!/bin/bash
# Klone (UW Hyak) GPU job: run every segmenter-bench arm on the 93 Seattle hold-out views of Jon's
# blind zero-score sheet (issue 246; docs/whole-face.md section 9(e)), so each arm's walkway share
# can be read against Jon's per-photo verdicts. Exploratory; nothing here is pre-registered.
#
#   B=/gscratch/makelab/$USER/whole-face-246/zero93       # code/ = git archive of this branch
#   sbatch --export=ALL,B=$B scripts/zero_segment_klone.sh
#
# Inputs: $B/views.txt (view ids, one per line) and the hold-out views under $HV.
# Outputs: $B/<map>/work/view_bands.jsonl and bands_meta.json per remap (copy those to the Mac).
#SBATCH --job-name=zero93seg
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --requeue
set -euo pipefail
: "${B:?set B}"
PY_GPU=${PY_GPU:-/gscratch/makelab/jonf/envs/sidewalkcv2/bin/python}
export HF_HOME=${HF_HOME:-/gscratch/scrubbed/$USER/hf}
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}   # gated SAM 3
HV=${HV:-/gscratch/makelab/$USER/whole-face-246/holdout/work/views/gsv}
V=$B/views/gsv
mkdir -p "$V"
while read -r id; do cp -n "$HV/$id.jpg" "$V/"; done < "$B/views.txt"
echo "views: $(ls "$V" | wc -l)"
cd "$B/code"
nvidia-smi --query-gpu=name --format=csv,noheader
for ARM in eomt-dinov3-ade eomt-cityscapes oneformer-cityscapes sam3; do
  case "$ARM" in
    eomt-dinov3-ade) MAPS="eomt-dinov3-ade eomt-dinov3-ade-paths"; BATCH=4 ;;
    oneformer-cityscapes) MAPS="$ARM"; BATCH=1 ;;
    *) MAPS="$ARM"; BATCH=4 ;;
  esac
  N="$B/$ARM/native"
  "$PY_GPU" -u scripts/segmenter_bench.py segment --arm "$ARM" --in "$B/views" --out "$N" --batch-size "$BATCH"
  for map in $MAPS; do
    Wk="$B/$map/work"
    "$PY_GPU" -u scripts/segmenter_bench.py remap --map "$map" --in "$N" --out "$Wk/labels"
    "$PY_GPU" -u scripts/nosidewalk_zeroshot.py bands --work "$Wk"
  done
done
