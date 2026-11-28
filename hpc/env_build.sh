#!/bin/bash
# Build the fed-ecg-unseen-hospital Python env on the cluster login node's /tmp and pack it to one tarball on home.
# An env built on NFS home imports torch in minutes, so it is built on local disk, packed once, and extracted
# to /local on each compute node by env_stage.sh. torch is the default PyPI CUDA build, which runs on the
# cluster GPU driver without a cuda module.
#   bash -l code/hpc/env_build.sh
set -euo pipefail
ENV_NAME=fedskew_env
BUILD=/tmp/$USER/${ENV_NAME}_build
PYBIN=/usr/bin/python3
export TMPDIR=/tmp
echo "##### ENV BUILD on $(hostname) $(date) #####"; $PYBIN --version
rm -rf "$BUILD"; mkdir -p "$BUILD"; cd "$BUILD"
$PYBIN -m venv venv
source venv/bin/activate
python -m pip install --no-cache-dir -U pip setuptools wheel
python -m pip install --no-cache-dir torch "numpy>=1.24,<3" "scipy>=1.10" "wfdb>=4.1" pytest
python - <<'PY'
import torch, numpy, scipy, wfdb
print("env OK | torch", torch.__version__, "| cuda", torch.version.cuda, "| numpy", numpy.__version__,
      "| scipy", scipy.__version__, "| wfdb", wfdb.__version__)
PY
deactivate
mv venv "$ENV_NAME"; mkdir -p "$HOME/envs"
tar czf "$HOME/envs/fed-ecg-unseen-hospital_env.tgz" -C "$BUILD" "$ENV_NAME"
ls -la "$HOME/envs/fed-ecg-unseen-hospital_env.tgz"
rm -rf "$BUILD"
echo "##### ENV BUILD DONE $(date) #####"
