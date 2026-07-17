#!/usr/bin/env bash
set -euo pipefail

# Ensure conda-provided libstdc++ is found before the system copy on older Linux systems.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

# Full CPU reproduction workflow for the manuscript AI/ML component.
# Run from the repository root:
#   bash scripts/workflows/run_full_reproduction.sh
# Optional: set DEVICE=cuda if Chemprop/CUDA is installed.
#   DEVICE=cuda bash scripts/workflows/run_full_reproduction.sh

DEVICE="${DEVICE:-cpu}"

echo "[1/5] Reproducing ChEMBL 11-target curation from deposited extracted/prestandardized source..."
bash scripts/workflows/run_reproduce_curation.sh

echo "[2/5] Recomputing dataset audit and PR-AUC baselines..."
python scripts/data_curation/make_dataset_audit.py \
  --datasets data/processed/chembl_target_datasets \
  --targets config/manuscript_targets.csv \
  --output results/model_evaluation/dataset_audit_11_targets.csv

echo "[3/5] Recomputing Chemprop seed-wise predictions, applicability-domain scores and prioritisation table..."
python scripts/model_evaluation/predict_flavonoid_library.py \
  --input data/inference/flavonoid_library_1146_smiles.csv \
  --models models/chemprop \
  --outdir results/model_predictions \
  --device "$DEVICE"

python scripts/model_evaluation/calculate_applicability_domain.py \
  --flavonoids data/inference/flavonoid_library_1146_smiles.csv \
  --data-dir data/processed/chembl_target_datasets \
  --output results/model_evaluation/applicability_domain_11_targets.csv

python scripts/model_evaluation/build_prioritisation_table.py \
  --predictions results/model_predictions/flavonoid_library_1146_seedwise_predictions.csv \
  --ad results/model_evaluation/applicability_domain_11_targets.csv \
  --output results/prioritisation/flavonoid_library_1146_prioritisation_table.csv

echo "[4/5] Recomputing fingerprint baseline models and controls..."
bash scripts/workflows/run_baseline_benchmarks.sh

echo "[5/5] Refreshing Fig. 5 source-data files..."
python scripts/figure_generation/make_fig5_source_data.py


echo "Done."
