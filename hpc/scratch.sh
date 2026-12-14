# Source in every SLURM job after env_stage.sh: creates the job's private node-local dir $SCRATCH_ROOT/<jobid>
# and removes it on exit. The University of Twente cluster's SLURM epilog does not clean /local, so the trap is required.
SCRATCH="${SCRATCH_ROOT:-/local}/${SLURM_JOB_ID:-$$}"
cleanup_node() {
  cd "${SLURM_SUBMIT_DIR:-/}" 2>/dev/null || cd /
  if [ -d "$SCRATCH" ]; then
    echo "[scratch $(date +%T)] removing $SCRATCH ($(du -sh "$SCRATCH" 2>/dev/null | cut -f1))"
    rm -rf "$SCRATCH"
  fi
}
trap cleanup_node EXIT SIGINT SIGTERM
mkdir -p "$SCRATCH"
export TMPDIR="$SCRATCH"
echo "[scratch $(date +%T)] $SCRATCH on $(hostname), $(df -h "${SCRATCH_ROOT:-/local}" | tail -1 | awk '{print $4}') free on ${SCRATCH_ROOT:-/local}"
