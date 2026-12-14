#!/bin/bash
# The one reproduction command. Run on the UTwente cluster login node from ~/projects/fed-ecg-unseen-hospital:
#   bash code/run_all.sh
# It checks the prerequisites and submits the pipeline as 3 SLURM jobs in dependency order: the PhysioNet 2021 cache from
# the raw recordings, one training array of 4 tasks on A40 GPUs that runs the 168 training runs of hpc/runs_unseen.txt
# (72.0 GPU-h by the runs' own timings), then the tables. The 4 tasks keep the job count well under the research QOS
# limits (100 jobs queued or running per user, 8 running at once); every run trains, none is skipped.
# On another cluster than the University of Twente one, set the variables of code/hpc/cluster.sh first, e.g.
#   GPU_PARTITION=gpu GPU_EXCLUDE= CPU_PARTITION=cpu SCRATCH_ROOT=/scratch bash code/run_all.sh
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PN2021_DIR="${PN2021_DIR:-$HOME/data/physionet-challenge-2021}"
ENV_TARBALL="${ENV_TARBALL:-$HOME/envs/fed-ecg-unseen-hospital_env.tgz}"
[ -f "$ENV_TARBALL" ] || { echo "ERROR: $ENV_TARBALL missing; build it first: bash -l code/hpc/env_build.sh" >&2; exit 1; }
cd "$PROJ"; mkdir -p logs
source code/hpc/cluster.sh
# The run lines of a comma-separated set of run lists, comment and blank lines skipped, as train.slurm reads them.
count() { local R N=0; IFS=',' read -r -a NAMES <<< "$1"
  for R in "${NAMES[@]}"; do N=$((N + $(grep -v '^\s*#' "code/hpc/runs_$R.txt" | grep -cv '^\s*$'))); done; echo "$N"; }
for f in training/ningbo evaluation-2021/weights.csv ptbxl-1.0.1/ptbxl_database.csv; do
  [ -e "$PN2021_DIR/$f" ] || { echo "ERROR: $PN2021_DIR/$f missing; fetch it first: bash code/fetch_data.sh" >&2; exit 1; }
done
cluster_check gpu cpu python
CACHE=$(sbatch --parsable "${CPU_SBATCH[@]}" code/hpc/cache_pn.slurm)
echo "submitted PhysioNet 2021 cache job $CACHE"
# The training array: every run of the lists below, in their order, PER_TASK runs per task over TASKS tasks, the last
# task taking the remainder; the array range follows N and PER_TASK, so no task is left without a line. SKIP_DONE=0,
# DRY_RUN=0 and NO_STAGE=0 are exported so that a value in the caller's shell can never make the reproduction skip,
# print or run outside the env, since sbatch passes the caller's environment to the job.
# --time: the per-task sums of the "seconds" field of results/runs/<name>/result.json under this layout (42 runs per
# task) are 71462 s, 70179 s, 64646 s and 52927 s (19.85 h, 19.49 h, 17.96 h, 14.70 h). That field leaves out each
# run's start-up and cache load, and the task's env extract and cache copy; the factor 1.5 covers these:
# 1.5 x 19.85 h = 29.78 h, rounded up to 30 h. The research QOS sets no MaxWall and main-gpu has MaxTime UNLIMITED.
LISTS=unseen TASKS=4 TIME=30:00:00
N=$(count $LISTS)
PER_TASK=$(( (N + TASKS - 1) / TASKS ))
export TRAINER=fedskew.train_pn2021 RESULTS=results/runs PER_TASK SKIP_DONE=0 DRY_RUN=0 NO_STAGE=0
J=$(RUNS=$LISTS sbatch --parsable "${GPU_SBATCH[@]}" --dependency=afterok:$CACHE \
  --array=0-$(( (N + PER_TASK - 1) / PER_TASK - 1 )) --time=$TIME code/hpc/train.slurm)
echo "submitted training job $J ($LISTS, $N runs, $(( (N + PER_TASK - 1) / PER_TASK )) tasks of at most $PER_TASK runs)"
TABLES=$(sbatch --parsable "${CPU_SBATCH[@]}" --dependency=afterok:$J code/hpc/tables.slurm)
echo "submitted tables job $TABLES"
