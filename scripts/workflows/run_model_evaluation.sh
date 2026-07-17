#!/usr/bin/env bash
set -euo pipefail

# Ensure conda-provided libstdc++ is found before the system copy on older Linux systems.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

python scripts/data_curation/make_dataset_audit.py \
  --datasets data/processed/chembl_target_datasets \
  --targets config/manuscript_targets.csv \
  --output results/model_evaluation/dataset_audit_11_targets.csv

bash scripts/workflows/run_baseline_benchmarks.sh

python scripts/figure_generation/make_fig5_source_data.py
