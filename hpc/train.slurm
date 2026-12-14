#!/bin/bash
# One or more federated runs per array task. RUNS names one run list, or several separated by commas, read as one list
# in the order given; each line is "<name> <arguments of the trainer>", comment and blank lines skipped. Each name is
# either a name, for code/hpc/runs_<name>.txt, or a path relative to the project folder. Array task k runs line k
# (0-based). TRAINER is the trainer: a module (default fedskew.train_pn2021) or a script path ending in .py
# relative to the project folder. RESULTS is the folder under the project folder that each run is copied into
# (default results/runs): a run writes $RESULTS/<name>/result.json and scores.npz (the validation and test
# probabilities). Submit from the project folder, with the GPU settings of code/hpc/cluster.sh (source it first):
#   RUNS=unseen sbatch "${GPU_SBATCH[@]}" --array=0-167 code/hpc/train.slurm
#   RUNS=<run list>.txt TRAINER=<script>.py RESULTS=<folder> sbatch "${GPU_SBATCH[@]}" --array=0-<lines - 1> \
#     code/hpc/train.slurm
# PER_TASK=n makes array task k run lines k*n to k*n+n-1 one after the other, for when the queue's per-user job
# limit leaves fewer slots than runs; the last task takes the remainder:
#   PER_TASK=4 RUNS=unseen sbatch "${GPU_SBATCH[@]}" --array=0-41 --time=08:00:00 code/hpc/train.slurm
# SKIP_DONE=1 skips a run whose $RESULTS/<name>/result.json exists, so a resubmission trains only the missing runs;
# by default every run trains, so a reproduction regenerates every result. DRY_RUN=1 prints the runs the task
# selects with the skip decision of each ("run <name>" or "skip <name>") and exits before the env, the cache or a GPU
# is touched; code/hpc/test-repro-layout.sh uses it. NO_STAGE=1 runs the selected runs with the trainer and the cache
# but without the env stage, the node-local scratch and the GPU check, with the python3 on PATH; it exists for the local
# test with a stand-in trainer that computes nothing. A run that fails does not stop the task: the next run goes on,
# and at the end the task names the failed runs and exits 1, so a job that waits with afterok does not start.
#SBATCH --job-name=unseen-train
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
RUNS="${RUNS:?set RUNS, e.g. RUNS=unseen}"
LISTS=()
IFS=',' read -r -a NAMES <<< "$RUNS"
for R in "${NAMES[@]}"; do
  case "$R" in
    */*|*.txt) L="$PROJ/$R" ;;
    *) L="$PROJ/code/hpc/runs_${R}.txt" ;;
  esac
  [ -f "$L" ] || { echo "ERROR: run list $L missing" >&2; exit 1; }
  LISTS+=("$L")
done
LIST="${LISTS[*]}"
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
# The run lines of every list in order, comment and blank lines skipped, then this task's slice of them.
ALL=$(for L in "${LISTS[@]}"; do grep -v '^\s*#' "$L" | grep -v '^\s*$' || true; done)
LINES=$(printf '%s\n' "$ALL" | sed -n "${FIRST},$((FIRST + PER_TASK - 1))p")
[ -n "$LINES" ] || { echo "ERROR: no line $((FIRST - 1)) in $LIST" >&2; exit 1; }
SKIP_DONE="${SKIP_DONE:-0}"
done_already() { [ "$SKIP_DONE" = 1 ] && [ -f "$PROJ/$RESULTS/$1/result.json" ]; }
if [ "${DRY_RUN:-0}" = 1 ]; then
  while read -r NAME ARGS; do
    if done_already "$NAME"; then echo "skip $NAME"; else echo "run $NAME"; fi
  done <<< "$LINES"
  exit 0
fi
CACHE="${FLPART_CACHE:-$HOME/data/fed-ecg-unseen-hospital-cache}"
FILES=(pn2021_signals.npy pn2021_meta.npz); HOW="run code/hpc/cache_pn.slurm first"
for f in "${FILES[@]}"; do [ -f "$CACHE/$f" ] || { echo "ERROR: $CACHE/$f missing; $HOW" >&2; exit 1; }; done

if [ "${NO_STAGE:-0}" = 1 ]; then
  PY=python3; SCRATCH="$(mktemp -d)"; trap 'rm -rf "$SCRATCH"' EXIT
  export PYTHONPATH="$PROJ/code:${PYTHONPATH:-}"
  cd "$PROJ"
else
  source "$PROJ/code/hpc/env_stage.sh"
  source "$PROJ/code/hpc/scratch.sh"
  export PYTHONPATH="$PROJ/code:$PYTHONPATH"
  cd "$PROJ"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  # fedskew.models.device() falls back to the CPU without a GPU; on the cluster a missing GPU is an error.
  $PY -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else "ERROR: torch sees no CUDA GPU (torch %s, CUDA %s)" % (torch.__version__, torch.version.cuda))'
fi
mkdir -p "$SCRATCH/cache"; for f in "${FILES[@]}"; do cp "$CACHE/$f" "$SCRATCH/cache/"; done
FAILED=""
while read -r NAME ARGS; do
  if done_already "$NAME"; then echo "[$NAME] skipped: $RESULTS/$NAME/result.json exists and SKIP_DONE=1"; continue; fi
  read -r -a ARGV <<< "$ARGS"
  echo "[$NAME $(date +%T)] $TRAINER $ARGS"
  rm -rf "$SCRATCH/out"
  if FLPART_CACHE="$SCRATCH/cache" $PY -u "${TRAIN_CMD[@]}" "${ARGV[@]}" --out "$SCRATCH/out" < /dev/null; then RC=0; else RC=$?; fi
  if [ "$RC" = 0 ] && [ -f "$SCRATCH/out/result.json" ] && mkdir -p "$PROJ/$RESULTS/$NAME" \
     && cp "$SCRATCH/out/"* "$PROJ/$RESULTS/$NAME/"; then
    echo "[$NAME $(date +%T)] done: $RESULTS/$NAME/result.json"
  else
    echo "[$NAME $(date +%T)] FAILED: trainer exit $RC or no result.json copied; going on with the next run" >&2
    FAILED="$FAILED $NAME"
  fi
done <<< "$LINES"
[ -z "$FAILED" ] || { echo "ERROR: failed runs of task $TASK:$FAILED" >&2; exit 1; }
