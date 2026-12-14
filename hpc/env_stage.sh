# Source in every SLURM job: extracts the packed env to $SCRATCH_ROOT/$USER/fed-ecg-unseen-hospital once per node and
# runs the Python the env carries (its python/ folder), or $ENV_PYTHON (code/hpc/cluster.sh) when set, with PYTHONPATH
# at the env's site-packages. A flock lets array tasks on one node share one extract.
export PYTHONNOUSERSITE=1   # the job imports only from its packed env, never from ~/.local
ENV_NAME=fedskew_env
ENV_TARBALL="${ENV_TARBALL:-$HOME/envs/fed-ecg-unseen-hospital_env.tgz}"
STAGE="${SCRATCH_ROOT:-/local}/$USER/fed-ecg-unseen-hospital"
if [ ! -f "$ENV_TARBALL" ]; then
  echo "ERROR: $ENV_TARBALL is missing. Build it on the login node: bash -l code/hpc/env_build.sh" >&2
  exit 1
fi
mkdir -p "$STAGE"
exec 9>"$STAGE/$ENV_NAME.lock"
flock 9
if [ ! -f "$STAGE/$ENV_NAME.ready" ] || [ "$ENV_TARBALL" -nt "$STAGE/$ENV_NAME.ready" ]; then
  echo "[env_stage $(date +%T)] extracting $ENV_NAME to $STAGE"
  rm -rf "$STAGE/$ENV_NAME"
  tar xzf "$ENV_TARBALL" -C "$STAGE"
fi
touch "$STAGE/$ENV_NAME.ready"
flock -u 9
export PY="${ENV_PYTHON:-$STAGE/$ENV_NAME/python/bin/python3}"
# The env's site-packages folder is named after the Python the env was built with; $PY must be that minor version, or
# the compiled packages will not import. The Python the env carries always is; an ENV_PYTHON set by hand may not be.
ENV_PY=$(ls "$STAGE/$ENV_NAME/lib" | grep -m1 '^python3\.')
NODE_PY=$($PY -c 'import sys; print("python%d.%d" % sys.version_info[:2])')
if [ "$ENV_PY" != "$NODE_PY" ]; then
  echo "ERROR: the env was built for $ENV_PY, but $PY is $NODE_PY; leave ENV_PYTHON empty or set it to a $ENV_PY" >&2
  exit 1
fi
export PYTHONPATH="$STAGE/$ENV_NAME/lib/$ENV_PY/site-packages${PYTHONPATH:+:$PYTHONPATH}"
