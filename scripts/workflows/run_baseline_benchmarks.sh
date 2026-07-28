#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

RF_N_ESTIMATORS="${RF_N_ESTIMATORS:-100}"
BOOTSTRAP_ITERATIONS="${BOOTSTRAP_ITERATIONS:-200}"

python scripts/model_training/train_baseline_models.py \
  --data-dir data/processed/chembl_target_datasets \
  --targets-file config/manuscript_targets.txt \
  --output-dir results/baseline_models \
  --models-dir models/baselines \
  --radius 2 \
  --n-bits 2048 \
  --random-seed 0 \
  --bootstrap-iterations "$BOOTSTRAP_ITERATIONS" \
  --top-k 20 \
  --rf-n-estimators "$RF_N_ESTIMATORS" \
  --models \
    Dummy_prevalence \
    MorganFP_LogisticRegression_balanced \
    MorganFP_RandomForest_balanced \
    MorganFP_LinearSVM_SGD_balanced \
  --save-models
