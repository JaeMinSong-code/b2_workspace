#!/usr/bin/env bash
# Build the `elevation_rl` conda environment for this workspace.
#
#   ./setup_env.sh                 # full install (Isaac Sim download is ~15 GB)
#   ISAACLAB_DIR=/path ./setup_env.sh
#
# Needs: conda (miniforge), an Isaac Lab 2.3.2 checkout (default ~/IsaacLab_50gpu),
# NVIDIA driver for Isaac Sim 5.1. Safe to re-run; finished steps are skipped by pip.
set -euo pipefail

ENV_NAME="${ENV_NAME:-elevation_rl}"
ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/IsaacLab_50gpu}"
WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WORKSPACE"

source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -n "$ENV_NAME" python=3.11 -y
fi
set +u; conda activate "$ENV_NAME"; set -u
python -m pip install --upgrade pip

# 1. Isaac Sim 5.1 (pip) and the matching CUDA 12.8 PyTorch build.
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

# 2. Isaac Lab from the local checkout (editable, shared with the other envs).
for pkg in isaaclab isaaclab_assets isaaclab_contrib isaaclab_rl isaaclab_tasks; do
    pip install -e "$ISAACLAB_DIR/source/$pkg"
done

# 3. The scripts select this local constraint fork ahead of other installed rsl_rl versions.
pip install -e "$WORKSPACE/source/rsl_rl_constraints"
pip install -e "$WORKSPACE/source/b2_elevation"
# tensordict: imported by isaaclab_rl.rsl_rl. Keep it pinned; newer releases pull in a newer torch.
pip install onnxruntime matplotlib tensorboard "tensordict==0.11.0" "torch==2.7.0"

python - <<'PY'
import importlib.metadata as md
for name in ("isaacsim", "isaaclab", "torch", "rsl_rl", "b2_elevation", "onnxruntime"):
    print(f"{name:14s} {md.version(name)}")
PY
echo "Done. Use it with:  conda activate $ENV_NAME"
