#!/usr/bin/env bash
set -euo pipefail

# Prefer conda-provided C/C++ runtime libraries over older system libraries.
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

python scripts/data_curation/reproduce_chembl_target_datasets.py   --processed-csv data/raw/chembl/chembl35_11target_activity_extracted_prestandardized.csv   --reference-processed-dir data/processed/chembl_target_datasets   --outdir results/curation/reproduced_target_datasets   --activity-types IC50,EC50,Ki,Kd,Km   --smiles-dedup-rule original_keep_first
