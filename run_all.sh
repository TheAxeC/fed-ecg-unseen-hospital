#!/bin/bash
# The one reproduction command. Run on the UTwente cluster login node from ~/projects/fed-ecg-unseen-hospital:
#   bash code/run_all.sh
# It checks the prerequisites and submits the pipeline as SLURM jobs in dependency order: the PhysioNet 2021 cache from
# the raw recordings, the 168 training runs of hpc/runs_unseen.txt on A40 GPUs (72.0 GPU-h by the runs' own timings),
# then the tables.
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PN2021_DIR="${PN2021_DIR:-$HOME/data/physionet-challenge-2021}"
ENV_TARBALL="${ENV_TARBALL:-$HOME/envs/fed-ecg-unseen-hospital_env.tgz}"
[ -f "$ENV_TARBALL" ] || { echo "ERROR: $ENV_TARBALL missing; build it first: bash -l code/hpc/env_build.sh" >&2; exit 1; }
cd "$PROJ"; mkdir -p logs
count() { grep -v '^\s*#' "code/hpc/runs_$1.txt" | grep -cv '^\s*$'; }
for f in training/ningbo evaluation-2021/weights.csv ptbxl-1.0.1/ptbxl_database.csv; do
  [ -e "$PN2021_DIR/$f" ] || { echo "ERROR: $PN2021_DIR/$f missing; fetch it first: bash code/fetch_data.sh" >&2; exit 1; }
done
CACHE=$(sbatch --parsable code/hpc/cache_pn.slurm)
echo "submitted PhysioNet 2021 cache job $CACHE"
DEPS=""
export TRAINER=fedskew.train_pn2021 RESULTS=results/runs PER_TASK=1
for R in unseen; do
  N=$(count $R)
  J=$(RUNS=$R sbatch --parsable --constraint=a40 --dependency=afterok:$CACHE --array=0-$((N - 1)) code/hpc/train.slurm)
  echo "submitted training job $J (runs_$R.txt, $N runs)"
  DEPS="$DEPS:$J"
done
TABLES=$(sbatch --parsable --dependency=afterok$DEPS code/hpc/tables.slurm)
echo "submitted tables job $TABLES"
