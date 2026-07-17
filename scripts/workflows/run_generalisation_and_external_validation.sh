#!/usr/bin/env bash
set -euo pipefail

# Prefer conda-provided C/C++ runtime libraries over older system libraries.
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

bash scripts/workflows/run_generalisation_validation.sh
bash scripts/workflows/run_external_validation.sh
