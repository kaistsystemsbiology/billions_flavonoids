#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  pwd
)"

cd "$ROOT_DIR"

if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

OUTDIR="${
  OUTDIR:-results/reproduction_check/curation
}"

python scripts/data_curation/reproduce_chembl_target_datasets.py \
  --processed-csv \
    data/raw/chembl/chembl35_11target_activity_extracted_prestandardized.csv \
  --reference-processed-dir \
    data/processed/chembl_target_datasets \
  --outdir "$OUTDIR" \
  --activity-types IC50,EC50,Ki,Kd,Km \
  --smiles-dedup-rule original_keep_first
