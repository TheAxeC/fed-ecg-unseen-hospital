#!/bin/bash
# The result tables from the finished runs and the label analyses: results/unseen_no_labels.txt, results/unseen_loss.txt,
# results/label_meaning.txt and results/label_physiology.txt. Submit from ~/projects/fed-ecg-unseen-hospital:
#   sbatch code/hpc/tables.slurm
#SBATCH --job-name=unseen-tables
#SBATCH --partition=main-gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
cd "$PROJ"
# label_meaning and label_physiology read a sample of the cache, from node-local scratch.
CACHE="${FLPART_CACHE:-$HOME/data/fed-ecg-unseen-hospital-cache}"
mkdir -p "$SCRATCH/cache"; cp "$CACHE/pn2021_signals.npy" "$CACHE/pn2021_meta.npz" "$SCRATCH/cache/"
$PY -u code/analysis/unseen_no_labels.py > results/unseen_no_labels.txt
$PY -u code/analysis/unseen_loss.py
for s in label_meaning label_physiology; do FLPART_CACHE="$SCRATCH/cache" $PY -u "code/analysis/$s.py"; done
