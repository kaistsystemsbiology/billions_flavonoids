#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

DEVICE="${DEVICE:-cpu}"
WORK_ROOT="${WORK_ROOT:-results/reproduction_check}"

CURATION_ROOT="$WORK_ROOT/curation"
DATA_DIR="$CURATION_ROOT/target_datasets"
MODEL_EVAL_DIR="$WORK_ROOT/model_evaluation"
PREDICTION_DIR="$WORK_ROOT/model_predictions"
PRIORITISATION_DIR="$WORK_ROOT/prioritisation"
BASELINE_RESULTS="$WORK_ROOT/baseline_models"
BASELINE_MODELS="$WORK_ROOT/models/baselines"
GENERALISATION_DIR="$WORK_ROOT/generalisation_validation"
HOLDOUT_MODELS="$WORK_ROOT/models/flavonoid_like_holdout_baselines"
EXTERNAL_DIR="$WORK_ROOT/external_validation"
FIG5_DIR="$WORK_ROOT/figure_source_data"

rm -rf "$WORK_ROOT"

mkdir -p \
  "$MODEL_EVAL_DIR" \
  "$PREDICTION_DIR" \
  "$PRIORITISATION_DIR" \
  "$BASELINE_RESULTS" \
  "$BASELINE_MODELS" \
  "$GENERALISATION_DIR" \
  "$HOLDOUT_MODELS" \
  "$EXTERNAL_DIR" \
  "$FIG5_DIR"

echo "[1/10] Reconstructing the 11 ChEMBL target datasets..."
python scripts/data_curation/reproduce_chembl_target_datasets.py \
  --processed-csv \
    data/raw/chembl/chembl35_11target_activity_extracted_prestandardized.csv \
  --reference-processed-dir \
    data/processed/chembl_target_datasets \
  --outdir "$CURATION_ROOT" \
  --activity-types IC50,EC50,Ki,Kd,Km \
  --smiles-dedup-rule original_keep_first

echo "[2/10] Auditing the reconstructed target datasets..."
python scripts/data_curation/make_dataset_audit.py \
  --datasets "$DATA_DIR" \
  --targets config/manuscript_targets.csv \
  --output "$MODEL_EVAL_DIR/dataset_audit_11_targets.csv"

echo "[3/10] Running deposited-checkpoint inference..."
python scripts/model_evaluation/predict_flavonoid_library.py \
  --input data/inference/flavonoid_library_1146_smiles.csv \
  --models models/chemprop \
  --outdir "$PREDICTION_DIR" \
  --device "$DEVICE"

python scripts/model_evaluation/calculate_applicability_domain.py \
  --flavonoids data/inference/flavonoid_library_1146_smiles.csv \
  --data-dir "$DATA_DIR" \
  --output "$MODEL_EVAL_DIR/applicability_domain_11_targets.csv"

python scripts/model_evaluation/build_prioritisation_table.py \
  --predictions \
    "$PREDICTION_DIR/flavonoid_library_1146_seedwise_predictions.csv" \
  --ad "$MODEL_EVAL_DIR/applicability_domain_11_targets.csv" \
  --output \
    "$PRIORITISATION_DIR/flavonoid_library_1146_prioritisation_table.csv"

echo "[4/10] Verifying inference, AD and prioritisation..."
python scripts/reproducibility/verify_downstream_outputs.py \
  --canonical-root results \
  --reproduced-root "$WORK_ROOT"

echo "[5/10] Reproducing the fingerprint baselines..."
python scripts/model_training/train_baseline_models.py \
  --data-dir "$DATA_DIR" \
  --targets-file config/manuscript_targets.txt \
  --output-dir "$BASELINE_RESULTS" \
  --models-dir "$BASELINE_MODELS" \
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
  --reproduced \
    "$BASELINE_RESULTS/baseline_model_metrics_11_targets.csv" \
  --fig5b \
    results/figure_source_data/fig5b_class_balance_benchmark.csv \
  --continuous-tolerance 5e-4

echo "[6/10] Reproducing the generalisation analyses..."
python scripts/model_evaluation/generate_chemprop_test_predictions.py \
  --data-dir "$DATA_DIR" \
  --models-dir models/chemprop \
  --targets-file config/manuscript_targets.txt \
  --outdir "$GENERALISATION_DIR" \
  --device "$DEVICE" \
  --batch-size 1024

python scripts/model_evaluation/similarity_stratified_validation.py \
  --data-dir "$DATA_DIR" \
  --targets-file config/manuscript_targets.txt \
  --chemprop-predictions \
    "$GENERALISATION_DIR/chemprop_test_predictions_11_targets.csv" \
  --baseline-predictions \
    "$BASELINE_RESULTS/baseline_model_test_predictions_11_targets.csv" \
  --outdir "$GENERALISATION_DIR" \
  --radius 2 \
  --n-bits 2048 \
  --top-k 20

python scripts/model_evaluation/flavonoid_like_holdout_validation.py \
  --data-dir "$DATA_DIR" \
  --flavonoids data/inference/flavonoid_library_1146_smiles.csv \
  --targets-file config/manuscript_targets.txt \
  --outdir "$GENERALISATION_DIR" \
  --models-dir "$HOLDOUT_MODELS" \
  --similarity-threshold 0.50 \
  --min-class-count 5 \
  --radius 2 \
  --n-bits 2048 \
  --random-seed 0 \
  --rf-n-estimators 80 \
  --top-k 20 \
  --save-models

echo "[7/10] Reproducing external overlap analyses..."
for MODE in train all; do
  if [[ "$MODE" == "train" ]]; then
    OUTDIR="$EXTERNAL_DIR/train_overlap_removed"
  else
    OUTDIR="$EXTERNAL_DIR/all_chembl_overlap_removed"
  fi

  python scripts/external_validation/prepare_external_validation_dataset.py \
    --external-csv \
      data/external_validation/bindingdb/bindingdb_external_activity_records_curated.csv \
      data/external_validation/pubchem_external_activity_records_curated.csv \
    --targets-file config/selected_target_uniprots.csv \
    --chembl-data-dir "$DATA_DIR" \
    --overlap-set "$MODE" \
    --outdir "$OUTDIR"

  python scripts/external_validation/evaluate_external_validation_baselines.py \
    --external-prepared \
      "$OUTDIR/external_validation_dataset_prepared.csv" \
    --targets-file config/selected_target_uniprots.csv \
    --baseline-models-dir "$BASELINE_MODELS" \
    --outdir "$OUTDIR"

  python scripts/external_validation/evaluate_external_validation_chemprop.py \
    --external-prepared \
      "$OUTDIR/external_validation_dataset_prepared.csv" \
    --targets-file config/selected_target_uniprots.csv \
    --chemprop-models-dir models/chemprop \
    --outdir "$OUTDIR" \
    --device "$DEVICE"
done

python scripts/external_validation/summarise_external_overlap_sensitivity.py \
  --train-dir "$EXTERNAL_DIR/train_overlap_removed" \
  --all-dir "$EXTERNAL_DIR/all_chembl_overlap_removed" \
  --outdir "$EXTERNAL_DIR/overlap_sensitivity"

echo "[8/10] Building Fig. 5 source tables from analysis results..."
python scripts/figure_generation/build_fig5_source_tables.py \
  --benchmark \
    results/model_evaluation/model_benchmark_11_targets.csv \
  --similarity \
    "$GENERALISATION_DIR/similarity_stratified_metrics_chemprop_only.csv" \
  --external-metrics \
    "$EXTERNAL_DIR/overlap_sensitivity/external_overlap_sensitivity_chemprop_metrics.csv" \
  --external-delta \
    "$EXTERNAL_DIR/overlap_sensitivity/external_overlap_sensitivity_chemprop_delta.csv" \
  --prioritisation \
    "$PRIORITISATION_DIR/flavonoid_library_1146_prioritisation_table.csv" \
  --annotations config/fig5_nomination_annotations.csv \
  --targets-file config/manuscript_targets.txt \
  --flavonoids data/inference/flavonoid_library_1146_smiles.csv \
  --chemprop-models-dir models/chemprop \
  --outdir "$FIG5_DIR"

echo "[9/10] Verifying Fig. 5 source tables..."
python scripts/figure_generation/verify_fig5_source_tables.py \
  --canonical-dir results/figure_source_data \
  --reproduced-dir "$FIG5_DIR" \
  --atol 1e-12

echo "[10/10] Exporting the reproduced Fig. 5 source workbook..."
python scripts/figure_generation/make_fig5_source_data.py \
  --source-dir "$FIG5_DIR" \
  --output \
    "$FIG5_DIR/Zhou and Lin et al-Source data_Figure 5.xlsx"

echo
echo "PASS: the reconstructed target datasets were used for downstream"
echo "checkpoint inference, baseline verification, generalisation analyses,"
echo "external overlap analyses and Fig. 5 source-table reconstruction."
echo
echo "Outputs are isolated under:"
echo "  $WORK_ROOT"
