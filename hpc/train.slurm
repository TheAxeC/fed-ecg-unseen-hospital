#!/bin/bash
# One federated run per array task. RUNS names a run list, one run per line: "<name> <arguments of the trainer>";
# array task k runs line k (0-based). RUNS is either a name, for code/hpc/runs_<RUNS>.txt, or a path relative to the
# project folder. TRAINER is the trainer: a module (default fedskew.train_pn2021) or a script path ending in .py
# relative to the project folder. RESULTS is the folder under the project folder that each run is copied into
# (default results/runs): a run writes $RESULTS/<name>/result.json and scores.npz (the validation and test
# probabilities). Submit from ~/projects/fed-ecg-unseen-hospital:
#   RUNS=unseen sbatch --constraint=a40 --array=0-167 code/hpc/train.slurm
#   RUNS=<run list>.txt TRAINER=<script>.py RESULTS=<folder> sbatch --constraint=a40 --array=0-<lines - 1> \
#     code/hpc/train.slurm
# PER_TASK=n makes array task k run lines k*n to k*n+n-1 one after the other, for when the queue's per-user job
# limit leaves fewer slots than runs:
#   PER_TASK=4 RUNS=unseen sbatch --constraint=a40 --array=0-41 --time=08:00:00 code/hpc/train.slurm
#SBATCH --job-name=unseen-train
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
RUNS="${RUNS:?set RUNS, e.g. RUNS=unseen}"
case "$RUNS" in
  */*|*.txt) LIST="$PROJ/$RUNS" ;;
  *) LIST="$PROJ/code/hpc/runs_${RUNS}.txt" ;;
esac
[ -f "$LIST" ] || { echo "ERROR: run list $LIST missing" >&2; exit 1; }
TRAINER="${TRAINER:-fedskew.train_pn2021}"
case "$TRAINER" in
  *.py) [ -f "$PROJ/$TRAINER" ] || { echo "ERROR: trainer $PROJ/$TRAINER missing" >&2; exit 1; }
        TRAIN_CMD=("$PROJ/$TRAINER") ;;
  *) TRAIN_CMD=(-m "$TRAINER") ;;
esac
RESULTS="${RESULTS:-results/runs}"
case "$RESULTS" in
  /*|..|../*|*/..|*/../*) echo "ERROR: RESULTS=$RESULTS must be a folder inside the project folder" >&2; exit 1 ;;
esac
TASK="${SLURM_ARRAY_TASK_ID:?submit as an array}"
PER_TASK="${PER_TASK:-1}"
FIRST=$((TASK * PER_TASK + 1))
LINES=$(grep -v '^\s*#' "$LIST" | grep -v '^\s*$' | sed -n "${FIRST},$((FIRST + PER_TASK - 1))p")
[ -n "$LINES" ] || { echo "ERROR: no line $((FIRST - 1)) in $LIST" >&2; exit 1; }
CACHE="${FLPART_CACHE:-$HOME/data/fl-partitioning-cache}"
FILES=(pn2021_signals.npy pn2021_meta.npz); HOW="run code/hpc/cache_pn.slurm first"
for f in "${FILES[@]}"; do [ -f "$CACHE/$f" ] || { echo "ERROR: $CACHE/$f missing; $HOW" >&2; exit 1; }; done

source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
cd "$PROJ"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# fedskew.models.device() falls back to the CPU without a GPU; on the cluster a missing GPU is an error.
$PY -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else "ERROR: torch sees no CUDA GPU (torch %s, CUDA %s)" % (torch.__version__, torch.version.cuda))'
mkdir -p "$SCRATCH/cache"; for f in "${FILES[@]}"; do cp "$CACHE/$f" "$SCRATCH/cache/"; done
while read -r NAME ARGS; do
  read -r -a ARGV <<< "$ARGS"
  echo "[$NAME $(date +%T)] $TRAINER $ARGS"
  rm -rf "$SCRATCH/out"
  FLPART_CACHE="$SCRATCH/cache" $PY -u "${TRAIN_CMD[@]}" "${ARGV[@]}" --out "$SCRATCH/out" < /dev/null
  mkdir -p "$PROJ/$RESULTS/$NAME"
  cp "$SCRATCH/out/"* "$PROJ/$RESULTS/$NAME/"
  echo "[$NAME $(date +%T)] done: $RESULTS/$NAME/result.json"
done <<< "$LINES"
