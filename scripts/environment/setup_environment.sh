#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/environment/setup_environment.sh --cpu [--name flavonoid-ai]
  bash scripts/environment/setup_environment.sh --gpu [--name flavonoid-ai-gpu]

The script creates a conda environment for the repository and installs Torch and
Chemprop with pip after the base RDKit/scikit-learn environment is created. This
avoids slow conda solves involving PyTorch while keeping RDKit in conda-forge.

Options:
  --cpu        Create CPU environment. Default name: flavonoid-ai
  --gpu        Create GPU environment. Default name: flavonoid-ai-gpu
  --name NAME  Override environment name.
  --force      Remove an existing environment with the same name before creating.
EOF
}

MODE="cpu"
ENV_NAME=""
FORCE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) MODE="cpu"; shift ;;
    --gpu) MODE="gpu"; shift ;;
    --name) ENV_NAME="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ "$MODE" == "cpu" ]]; then
  ENV_FILE="envs/environment_cpu.yml"
  ENV_NAME="${ENV_NAME:-flavonoid-ai}"
  TORCH_INSTALL=("torch==1.13.1+cpu" "-f" "https://download.pytorch.org/whl/cpu/torch_stable.html")
  TORCH_FALLBACK=("torch==1.13.1")
  REQ_FILE="envs/requirements_cpu.txt"
else
  ENV_FILE="envs/environment_gpu.yml"
  ENV_NAME="${ENV_NAME:-flavonoid-ai-gpu}"
  TORCH_INSTALL=("torch==1.13.1+cu117" "--extra-index-url" "https://download.pytorch.org/whl/cu117")
  TORCH_FALLBACK=("torch==1.13.1")
  REQ_FILE="envs/requirements_gpu.txt"
fi

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  if [[ "$FORCE" == "1" ]]; then
    conda env remove -y -n "$ENV_NAME"
  else
    echo "Conda environment '$ENV_NAME' already exists. Use --force to rebuild."
    exit 0
  fi
fi

create_env() {
  if command -v mamba >/dev/null 2>&1; then
    mamba env create -n "$ENV_NAME" -f "$ENV_FILE"
  elif command -v micromamba >/dev/null 2>&1; then
    micromamba env create -n "$ENV_NAME" -f "$ENV_FILE"
  elif conda env create --help 2>/dev/null | grep -q -- '--solver'; then
    conda env create --solver=libmamba -n "$ENV_NAME" -f "$ENV_FILE"
  else
    conda env create -n "$ENV_NAME" -f "$ENV_FILE"
  fi
}

create_env

CONDA_ENV_PREFIX=$(conda run -n "$ENV_NAME" python -c "import sys; print(sys.prefix)")
export LD_LIBRARY_PATH="${CONDA_ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

echo "Installing Torch for $MODE..."
if ! conda run -n "$ENV_NAME" python -m pip install "${TORCH_INSTALL[@]}"; then
  echo "Preferred Torch install failed; trying fallback torch==1.13.1 from PyPI."
  conda run -n "$ENV_NAME" python -m pip install "${TORCH_FALLBACK[@]}"
fi

echo "Installing Chemprop and Python pip requirements..."
conda run -n "$ENV_NAME" python -m pip install -r "$REQ_FILE"

echo "Running sanity check..."
conda run -n "$ENV_NAME" python - <<'PYCHECK'
import os
import pandas, numpy, sklearn, rdkit, torch
import chemprop
print('Environment ready')
print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
print('CONDA_PREFIX:', os.environ.get('CONDA_PREFIX'))
PYCHECK

cat <<EOF

Done.
Activate with:
  conda activate $ENV_NAME

For older Linux systems, the workflow scripts automatically prefer the conda
runtime libraries. If importing RDKit still reports a GLIBCXX error, run:
  export LD_LIBRARY_PATH="\$CONDA_PREFIX/lib:\${LD_LIBRARY_PATH:-}"
EOF
