#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

CHECK_RESULTS="results/baseline_models_fig5_check"
CHECK_MODELS="models/baselines_fig5_check"

rm -rf "$CHECK_RESULTS" "$CHECK_MODELS"

python scripts/model_training/train_baseline_models.py \
  --data-dir data/processed/chembl_target_datasets \
  --targets-file config/manuscript_targets.txt \
  --output-dir "$CHECK_RESULTS" \
  --models-dir "$CHECK_MODELS" \
  --radius 2 \
  --n-bits 2048 \
  --random-seed 0 \
  --bootstrap-iterations 0 \
  --top-k 20 \
  --rf-n-estimators 80 \
  --models \
    Dummy_prevalence \
    MorganFP_LogisticRegression_balanced \
    MorganFP_RandomForest_balanced \
    MorganFP_LinearSVM_balanced \
  --save-models

python scripts/model_evaluation/verify_fig5b_baseline.py \
  --reference results/model_evaluation/model_benchmark_11_targets.csv \
  --reproduced "$CHECK_RESULTS/baseline_model_metrics_11_targets.csv" \
  --fig5b results/figure_source_data/fig5b_class_balance_benchmark.csv \
  --continuous-tolerance 5e-4

echo
echo "The reproduced files are in:"
echo "  $CHECK_RESULTS"
echo "  $CHECK_MODELS"
echo
echo "Do not replace the canonical repository files until the verification reports PASS."
