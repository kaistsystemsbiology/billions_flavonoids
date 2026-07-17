#!/usr/bin/env bash
set -euo pipefail

# Prefer conda-provided C/C++ runtime libraries over older system libraries.
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

mkdir -p results/external_validation

# Optional internet step. It is skipped unless RUN_BINDINGDB_FETCH=1 is set.
if [[ "${RUN_BINDINGDB_FETCH:-0}" == "1" ]]; then
  echo "[external] Fetching BindingDB records for selected targets..."
  python scripts/external_validation/fetch_bindingdb_external_records.py \
    --targets config/selected_target_uniprots.csv \
    --outdir data/external_validation/bindingdb
else
  echo "[external] Skipping BindingDB fetch. Set RUN_BINDINGDB_FETCH=1 to enable internet download."
fi

# Optional PubChem fetch. Requires config/pubchem_selected_target_aids.csv or template edited in place.
if [[ "${RUN_PUBCHEM_FETCH:-0}" == "1" ]]; then
  AID_MAP="${PUBCHEM_AID_MAP:-config/pubchem_selected_target_aids.csv}"
  echo "[external] Fetching PubChem BioAssay records using $AID_MAP..."
  python scripts/external_validation/fetch_pubchem_assay_records.py \
    --aid-map "$AID_MAP" \
    --outdir data/external_validation/pubchem
else
  echo "[external] Skipping PubChem fetch. Set RUN_PUBCHEM_FETCH=1 and provide PUBCHEM_AID_MAP to enable."
fi

echo "[external] Preparing external validation records..."
python scripts/external_validation/prepare_external_validation_dataset.py \
  --external-csv data/external_validation/bindingdb/bindingdb_external_activity_records_curated.csv data/external_validation/pubchem_external_activity_records_curated.csv \
  --targets-file config/selected_target_uniprots.csv \
  --chembl-data-dir data/processed/chembl_target_datasets \
  --outdir results/external_validation


# Optional step: retrain fingerprint baseline models in the current Python/scikit-learn
# environment before external validation. This avoids joblib version warnings when
# moving the repository between systems. Set RETRAIN_BASELINES=1 to enable.
if [[ "${RETRAIN_BASELINES:-0}" == "1" ]]; then
  echo "[external] Retraining fingerprint baseline models in the current environment..."
  python scripts/model_training/train_baseline_models.py \
    --data-dir data/processed/chembl_target_datasets \
    --targets-file config/manuscript_targets.txt \
    --output-dir results/baseline_models \
    --models-dir models/baselines \
    --rf-n-estimators "${RF_N_ESTIMATORS:-100}" \
    --bootstrap-iterations "${BOOTSTRAP_ITERATIONS:-200}" \
    --top-k 20 \
    --save-models
else
  echo "[external] Using existing saved fingerprint baseline models. Set RETRAIN_BASELINES=1 to regenerate them locally."
fi

echo "[external] Evaluating external validation records with saved fingerprint baseline models..."
python scripts/external_validation/evaluate_external_validation_baselines.py \
  --external-prepared results/external_validation/external_validation_dataset_prepared.csv \
  --targets-file config/selected_target_uniprots.csv \
  --baseline-models-dir models/baselines \
  --outdir results/external_validation

echo "[external] Evaluating external validation records with deposited Chemprop checkpoints..."
python scripts/external_validation/evaluate_external_validation_chemprop.py \
  --external-prepared results/external_validation/external_validation_dataset_prepared.csv \
  --targets-file config/selected_target_uniprots.csv \
  --chemprop-models-dir models/chemprop \
  --outdir results/external_validation \
  --device "${DEVICE:-cpu}"

echo "[external] Done. Check results/external_validation/."
