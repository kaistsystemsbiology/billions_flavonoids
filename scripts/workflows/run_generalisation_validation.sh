#!/usr/bin/env bash
set -euo pipefail

# Prefer conda-provided C/C++ runtime libraries over older system libraries.
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi


# Generalisation validation workflow for the 11 manuscript targets.
# Run from repository root after activating the flavonoid-ai environment.

mkdir -p results/generalisation_validation

echo "[1/3] Generating Chemprop test-set predictions..."
python scripts/model_evaluation/generate_chemprop_test_predictions.py --device cpu --batch-size 1024

echo "[2/3] Running similarity-stratified validation..."
python scripts/model_evaluation/similarity_stratified_validation.py

echo "[3/3] Running flavonoid-like holdout validation using fingerprint baselines..."
python scripts/model_evaluation/flavonoid_like_holdout_validation.py \
  --similarity-threshold 0.50 \
  --min-class-count 5 \
  --rf-n-estimators 80 \
  --save-models

echo "Done. See results/generalisation_validation/."
