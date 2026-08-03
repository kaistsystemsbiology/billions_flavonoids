#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

usage() {
  cat <<'EOF_USAGE'
Usage:
  bash scripts/environment/setup_environment.sh --cpu [--name flavonoid-ai]
  bash scripts/environment/setup_environment.sh --gpu [--name flavonoid-ai-gpu]

Options:
  --cpu        Create the CPU environment. Default name: flavonoid-ai
  --gpu        Create the GPU environment. Default name: flavonoid-ai-gpu
  --name NAME  Override the environment name.
  --force      Remove an existing environment with the same name before creating it.
EOF_USAGE
}

MODE="cpu"
ENV_NAME=""
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) MODE="cpu"; shift ;;
    --gpu) MODE="gpu"; shift ;;
    --name)
      [[ $# -ge 2 ]] || { echo "--name requires a value" >&2; exit 2; }
      ENV_NAME="$2"
      shift 2
      ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ "$MODE" == "cpu" ]]; then
  ENV_FILE="envs/environment_cpu.yml"
  ENV_NAME="${ENV_NAME:-flavonoid-ai}"
  LOCKED_ENV=1
  REQ_FILE=""
else
  ENV_FILE="envs/environment_gpu.yml"
  ENV_NAME="${ENV_NAME:-flavonoid-ai-gpu}"
  LOCKED_ENV=0
  TORCH_INSTALL=("torch==1.13.1+cu117" "--extra-index-url" "https://download.pytorch.org/whl/cu117")
  TORCH_FALLBACK=("torch==1.13.1")
  REQ_FILE="envs/requirements_gpu.txt"
fi

REQUIRED_FILES=("$ENV_FILE")

if [[ "$LOCKED_ENV" != "1" ]]; then
  REQUIRED_FILES+=("$REQ_FILE")
fi

for required_file in "${REQUIRED_FILES[@]}"; do
  [[ -f "$required_file" ]] || {
    echo "Missing required file: $required_file" >&2
    exit 1
  }
done

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  if [[ "$FORCE" == "1" ]]; then
    conda env remove -y -n "$ENV_NAME"
  else
    echo "Conda environment '$ENV_NAME' already exists. Use --force to rebuild it."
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

CONDA_ENV_PREFIX="$(conda run -n "$ENV_NAME" python -c 'import sys; print(sys.prefix)')"
export LD_LIBRARY_PATH="${CONDA_ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

if [[ "$LOCKED_ENV" == "1" ]]; then
  echo "Using the exact locked CPU environment from $ENV_FILE."
else
  conda run -n "$ENV_NAME" python -m pip install --upgrade "pip<25"

  echo "Installing PyTorch for $MODE..."
  if ! conda run -n "$ENV_NAME" python -m pip install "${TORCH_INSTALL[@]}"; then
    echo "Preferred PyTorch install failed; trying torch==1.13.1 from PyPI."
    conda run -n "$ENV_NAME" python -m pip install "${TORCH_FALLBACK[@]}"
  fi

  echo "Installing Chemprop and Python requirements..."
  conda run -n "$ENV_NAME" python -m pip install -r "$REQ_FILE"
fi

if [[ ! -x "$CONDA_ENV_PREFIX/bin/chemprop_predict" ]]; then
  echo "chemprop_predict was not installed correctly." >&2
  exit 1
fi

"$CONDA_ENV_PREFIX/bin/chemprop_predict" --help >/dev/null

echo "Running environment check..."
"$CONDA_ENV_PREFIX/bin/python" - <<'PY'
from importlib.metadata import version
import sys
import numpy
import pandas
import scipy
import sklearn
import torch
from rdkit import rdBase

print("python:", sys.version.split()[0])
print("torch:", torch.__version__)
print("chemprop:", version("chemprop"))
print("numpy:", numpy.__version__)
print("pandas:", pandas.__version__)
print("scipy:", scipy.__version__)
print("scikit-learn:", sklearn.__version__)
print("rdkit:", rdBase.rdkitVersion)
print("cuda available:", torch.cuda.is_available())
PY

CHECKPOINT="$(find models/chemprop -type f -name model.pt -print -quit 2>/dev/null || true)"
if [[ -n "$CHECKPOINT" ]]; then
  echo "Checking deposited checkpoint..."
  CHECKPOINT_PATH="$CHECKPOINT" "$CONDA_ENV_PREFIX/bin/python" - <<'PY'
import os
import torch

path = os.environ["CHECKPOINT_PATH"]
checkpoint = torch.load(path, map_location="cpu")
if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
    raise RuntimeError(f"Unexpected checkpoint format: {path}")
print("checkpoint loading: OK")
PY
else
  echo "No deposited Chemprop checkpoint was found; checkpoint loading was not tested."
fi

cat <<EOF_DONE

Environment ready.
Activate with:
  conda activate $ENV_NAME
EOF_DONE
