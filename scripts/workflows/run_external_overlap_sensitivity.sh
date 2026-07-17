#!/usr/bin/env bash
set -euo pipefail

# Prefer conda-provided C/C++ runtime libraries over older system libraries.
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi


EXTERNAL_CSV_ARGS=(data/external_validation/bindingdb/bindingdb_external_activity_records_curated.csv data/external_validation/pubchem_external_activity_records_curated.csv)
TARGETS_FILE=config/selected_target_uniprots.csv
CHEMBL_DATA_DIR=data/processed/chembl_target_datasets
BASELINE_DIR=models/baselines
CHEMPROP_DIR=models/chemprop
DEVICE=${DEVICE:-cpu}

# Require external records unless the user explicitly asks the workflow to fetch BindingDB/PubChem.
BINDINGDB_CSV=data/external_validation/bindingdb/bindingdb_external_activity_records_curated.csv
PUBCHEM_CSV=data/external_validation/pubchem_external_activity_records_curated.csv
if [[ "${RUN_BINDINGDB_FETCH:-0}" != "1" && "${RUN_PUBCHEM_FETCH:-0}" != "1" ]]; then
  if [[ ! -s "$BINDINGDB_CSV" && ! -s "$PUBCHEM_CSV" ]]; then
    echo "[external-overlap] No external validation records found." >&2
    echo "[external-overlap] Either copy BindingDB/PubChem curated CSV files into data/external_validation/ or rerun with:" >&2
    echo "  RUN_BINDINGDB_FETCH=1 RETRAIN_BASELINES=1 DEVICE=${DEVICE} bash scripts/workflows/run_external_overlap_sensitivity.sh" >&2
    exit 2
  fi
fi

if [[ "${RUN_BINDINGDB_FETCH:-0}" == "1" ]]; then
  echo "[external-overlap] Fetching BindingDB records..."
  python scripts/external_validation/fetch_bindingdb_external_records.py \
    --targets "$TARGETS_FILE" \
    --outdir data/external_validation/bindingdb
fi

if [[ "${RUN_PUBCHEM_FETCH:-0}" == "1" ]]; then
  AID_MAP="${PUBCHEM_AID_MAP:-config/pubchem_selected_target_aids.csv}"
  echo "[external-overlap] Fetching PubChem records using $AID_MAP..."
  python scripts/external_validation/fetch_pubchem_assay_records.py \
    --aid-map "$AID_MAP" \
    --outdir data/external_validation/pubchem
fi

for MODE in train all; do
  if [[ "$MODE" == "train" ]]; then
    OUTDIR=results/external_validation/train_overlap_removed
    LABEL="training-set exact-overlap removal"
  else
    OUTDIR=results/external_validation/all_chembl_overlap_removed
    LABEL="all-ChEMBL exact-overlap removal"
  fi
  echo "[external-overlap] Preparing external dataset with $LABEL..."
  python scripts/external_validation/prepare_external_validation_dataset.py \
    --external-csv "${EXTERNAL_CSV_ARGS[@]}" \
    --targets-file "$TARGETS_FILE" \
    --chembl-data-dir "$CHEMBL_DATA_DIR" \
    --overlap-set "$MODE" \
    --outdir "$OUTDIR"

  if [[ "${RETRAIN_BASELINES:-0}" == "1" && "$MODE" == "train" ]]; then
    echo "[external-overlap] Retraining fingerprint baseline models..."
    python scripts/model_training/train_baseline_models.py \
      --data-dir "$CHEMBL_DATA_DIR" \
      --targets-file config/manuscript_targets.txt \
      --output-dir results/baseline_models \
      --models-dir "$BASELINE_DIR" \
      --rf-n-estimators "${RF_N_ESTIMATORS:-100}" \
      --bootstrap-iterations "${BOOTSTRAP_ITERATIONS:-200}" \
      --top-k 20 \
      --save-models
  fi

  echo "[external-overlap] Evaluating fingerprint baselines for $LABEL..."
  python scripts/external_validation/evaluate_external_validation_baselines.py \
    --external-prepared "$OUTDIR/external_validation_dataset_prepared.csv" \
    --targets-file "$TARGETS_FILE" \
    --baseline-models-dir "$BASELINE_DIR" \
    --outdir "$OUTDIR"

  echo "[external-overlap] Evaluating Chemprop for $LABEL..."
  python scripts/external_validation/evaluate_external_validation_chemprop.py \
    --external-prepared "$OUTDIR/external_validation_dataset_prepared.csv" \
    --targets-file "$TARGETS_FILE" \
    --chemprop-models-dir "$CHEMPROP_DIR" \
    --outdir "$OUTDIR" \
    --device "$DEVICE"
done

python scripts/external_validation/summarise_external_overlap_sensitivity.py \
  --train-dir results/external_validation/train_overlap_removed \
  --all-dir results/external_validation/all_chembl_overlap_removed \
  --outdir results/external_validation/overlap_sensitivity

echo "[external-overlap] Done. See results/external_validation/overlap_sensitivity/."
