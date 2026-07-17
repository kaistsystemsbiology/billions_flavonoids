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

echo "[1/6] Reproducing ChEMBL 11-target curation from deposited extracted/prestandardized source..."
bash scripts/workflows/run_reproduce_curation.sh

echo "[2/6] Recomputing dataset audit and PR-AUC baselines..."
python scripts/data_curation/make_dataset_audit.py \
  --datasets data/processed/chembl_target_datasets \
  --targets config/manuscript_targets.csv \
  --output results/model_evaluation/dataset_audit_11_targets.csv

echo "[3/6] Recomputing Chemprop seed-wise predictions, applicability-domain scores and prioritisation table..."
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

echo "[4/6] Recomputing fingerprint baseline models and controls..."
bash scripts/workflows/run_baseline_benchmarks.sh

echo "[5/6] Refreshing Fig. 5 source-data files..."
python scripts/figure_generation/make_fig5_source_data.py

echo "[6/6] Writing reproduction summary..."
python - <<'PY'
from pathlib import Path
import pandas as pd

lines = []
lines.append('# Full reproduction summary\n')

cur = Path('results/curation/reproduced_target_datasets/reports/reproduction_comparison_against_reference.csv')
if cur.exists():
    df = pd.read_csv(cur)
    matched = int((df['status'] == 'matched').sum())
    lines.append(f'- Curation reference comparison: {matched}/{len(df)} files matched set-wise.')
else:
    lines.append('- Curation reference comparison: missing.')

pred = Path('results/model_predictions/flavonoid_library_1146_seedwise_predictions.csv')
if pred.exists():
    p = pd.read_csv(pred)
    lines.append(f'- Chemprop inference table: {len(p)} flavonoids, {len(p.columns)} columns.')
else:
    lines.append('- Chemprop inference table: missing.')

pri = Path('results/prioritisation/flavonoid_library_1146_prioritisation_table.csv')
if pri.exists():
    p = pd.read_csv(pri)
    lines.append(f'- Prioritisation table: {len(p)} compound-target rows.')
else:
    lines.append('- Prioritisation table: missing.')

bench = Path('results/baseline_models/baseline_model_metrics_11_targets.csv')
if bench.exists():
    b = pd.read_csv(bench)
    lines.append(f'- Baseline benchmark table: {len(b)} rows across {b["target"].nunique() if "target" in b.columns else "NA"} targets.')
else:
    lines.append('- Baseline benchmark table: missing.')

figdir = Path('results/figure_source_data')
if figdir.exists():
    files = sorted(x.name for x in figdir.glob('*.csv'))
    lines.append(f'- Fig. 5 source-data CSV files: {len(files)} files.')
    for name in files:
        lines.append(f'  - {name}')
else:
    lines.append('- Fig. 5 source-data directory: missing.')

out = Path('results/FULL_REPRODUCTION_SUMMARY.md')
out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(out.read_text())
PY

echo "Done. See results/FULL_REPRODUCTION_SUMMARY.md"
