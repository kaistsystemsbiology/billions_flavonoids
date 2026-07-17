#!/usr/bin/env bash
set -euo pipefail

# Ensure conda-provided libstdc++ is found before the system copy on older Linux systems.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi
python scripts/model_evaluation/predict_flavonoid_library.py   --input data/inference/flavonoid_library_1146_smiles.csv   --models models/chemprop   --outdir results/model_predictions   --device cpu
python scripts/model_evaluation/calculate_applicability_domain.py   --flavonoids data/inference/flavonoid_library_1146_smiles.csv   --data-dir data/processed/chembl_target_datasets   --output results/model_evaluation/applicability_domain_11_targets.csv
python scripts/model_evaluation/build_prioritisation_table.py   --predictions results/model_predictions/flavonoid_library_1146_seedwise_predictions.csv   --ad results/model_evaluation/applicability_domain_11_targets.csv   --output results/prioritisation/flavonoid_library_1146_prioritisation_table.csv
python scripts/figure_generation/make_fig5_source_data.py
