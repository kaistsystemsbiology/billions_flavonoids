# Generalisation and external-validation summary

## Completed analyses

### 1. Similarity-stratified validation for all 11 manuscript targets

Chemprop test-set compounds were stratified by maximum Morgan-fingerprint Tanimoto similarity to the corresponding target-specific training set.

| similarity bin | target bins | total n | median normalized AUPRC | median AUROC |
|---|---:|---:|---:|---:|
| <0.30 | 11 | 85 | 0.171 | 0.505 |
| 0.30–0.50 | 11 | 317 | 0.583 | 0.731 |
| 0.50–0.70 | 11 | 1,003 | 0.865 | 0.910 |
| ≥0.70 | 11 | 1,351 | 0.941 | 0.945 |

Interpretation: Chemprop performance was strongest for compounds closer to the training distribution and decreased in the lowest-similarity bins. This supports an applicability-domain-limited interpretation of model scores.

### 2. Flavonoid-like holdout for all feasible targets

ChEMBL compounds were classified as flavonoid-like if they matched broad flavonoid-core SMARTS patterns or had maximum Tanimoto similarity ≥0.50 to the 1,146-flavonoid inference library. Flavonoid-like compounds were withheld as target-specific holdout sets. Fingerprint-based baseline models were trained on non-flavonoid-like compounds and evaluated on the flavonoid-like holdouts.

Feasible targets with sufficient positive and negative holdout examples: EGFR, ESR1, DPP4, AChE, MAOB and COX2.

Targets with insufficient class representation: AKT1, AR, PPARA, HSP90AA1 and ADRB1.

| target | best model | holdout n | positives | negatives | AUROC | AUPRC | normalized AUPRC | MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| COX2 | MorganFP_RandomForest_balanced | 38 | 21 | 17 | 0.994 | 0.996 | 0.990 | 0.894 |
| ESR1 | MorganFP_RandomForest_balanced | 62 | 53 | 9 | 0.943 | 0.990 | 0.932 | 0.000 |
| AChE | MorganFP_RandomForest_balanced | 187 | 133 | 54 | 0.768 | 0.896 | 0.641 | 0.420 |
| MAOB | MorganFP_LogisticRegression_balanced | 287 | 210 | 77 | 0.745 | 0.892 | 0.598 | 0.337 |
| EGFR | MorganFP_RandomForest_balanced | 31 | 25 | 6 | 0.680 | 0.910 | 0.533 | 0.289 |
| DPP4 | MorganFP_LinearSVM_SGD_balanced | 26 | 8 | 18 | 0.569 | 0.532 | 0.324 | 0.178 |

Interpretation: The holdout analysis showed target-dependent generalisation to flavonoid-like compounds withheld from training. Support was strongest for COX2, AChE and MAOB among the five selected target classes with feasible evaluation; EGFR showed moderate support, and AR could not be evaluated because the flavonoid-like holdout contained insufficient inactive examples.

## External BindingDB/PubChem validation module

The package now includes external-validation-ready code for the five model-prioritised targets: AR, EGFR, COX2, MAOB and AChE.

Scripts:

- `scripts/external_validation/fetch_bindingdb_external_records.py`
- `scripts/external_validation/fetch_pubchem_assay_records.py`
- `scripts/external_validation/prepare_external_validation_dataset.py`
- `scripts/external_validation/evaluate_external_validation_baselines.py`
- `scripts/workflows/run_external_validation.sh`
- `scripts/workflows/run_generalisation_and_external_validation.sh`

The current environment had no DNS/internet access and no uploaded BindingDB/PubChem records. The external-validation code was therefore executed in dry-run mode and produced empty status files rather than quantitative external metrics.

Dry-run status:

- `results/external_validation/external_validation_preparation_status.csv`: no external records found.
- `results/external_validation/external_validation_benchmark_status.csv`: prepared external dataset empty.

To run the BindingDB external validation on a machine with internet access:

```bash
RUN_BINDINGDB_FETCH=1 bash scripts/workflows/run_external_validation.sh
```

To run using local BindingDB/PubChem files, place curated CSVs at:

```text
data/external_validation/bindingdb/bindingdb_external_activity_records_curated.csv
data/external_validation/pubchem_external_activity_records_curated.csv
```

Then run:

```bash
bash scripts/workflows/run_external_validation.sh
```

## Recommended manuscript interpretation

These analyses support a conservative conclusion: the models provide target-associated prioritisation scores within a defined applicability domain. They should not be interpreted as calibrated probabilities of therapeutic efficacy.
