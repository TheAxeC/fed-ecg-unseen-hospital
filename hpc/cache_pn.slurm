#!/bin/bash
# Build the PhysioNet 2021 cache from the raw recordings into $FLPART_CACHE (default ~/data/fed-ecg-unseen-hospital-cache)
# and write results/data/pn2021_summary.json. Submit from ~/projects/fed-ecg-unseen-hospital:
#   sbatch code/hpc/cache_pn.slurm
#SBATCH --job-name=unseen-cache-pn
#SBATCH --partition=main-gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
cd "$PROJ"
# The raw recordings are read from node-local scratch, copied as one stream.
SRC="${PN2021_DIR:-$HOME/data/physionet-challenge-2021}"
mkdir -p "$SCRATCH/pn2021" "$SCRATCH/cache" results/data
tar -C "$SRC" -cf - training evaluation-2021 ptbxl-1.0.1 | tar -C "$SCRATCH/pn2021" -xf -
PN2021_DIR="$SCRATCH/pn2021" FLPART_CACHE="$SCRATCH/cache" $PY -u -m fedskew.physionet2021
OUT="${FLPART_CACHE:-$HOME/data/fed-ecg-unseen-hospital-cache}"
mkdir -p "$OUT"
cp "$SCRATCH"/cache/pn2021_signals.npy "$SCRATCH"/cache/pn2021_meta.npz "$OUT/"
