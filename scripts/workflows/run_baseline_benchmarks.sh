#!/usr/bin/env bash
set -euo pipefail

# Ensure conda-provided libstdc++ is found before the system copy on older Linux systems.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

# CPU-only benchmark against simple molecular classifiers.
# The deposited artifact uses 20 random-forest trees for a lightweight,
# deterministic reproducibility run. Increase --rf-n-estimators to 100 or 500
# for a more computationally intensive sensitivity analysis.
python scripts/model_training/train_baseline_models.py \
  --data-dir data/processed/chembl_target_datasets \
  --targets-file config/manuscript_targets.txt \
  --output-dir results/baseline_models \
  --models-dir models/baselines \
  --radius 2 \
  --n-bits 2048 \
  --random-seed 0 \
  --bootstrap-iterations 0 \
  --top-k 20 \
  --rf-n-estimators 20 \
  --save-models
