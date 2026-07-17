# ChEMBL 11-target data-curation reproduction report
Source used: `preprocessed ChEMBL CSV /mnt/data/target_pkg/flavonoid_target_prediction/data/raw/chembl/chembl_smis_pic50_processed.csv`
Targets: EGFR, ESR1, AKT1, AR, DPP4, PPARA, AChE, MAOB, COX2, HSP90AA1, ADRB1
Activity types used: `IC50,EC50,Ki,Kd,Km`
SMILES deduplication rule: `original_keep_first`

## Reproduction status
Matched files against reference: 44/44.
All generated `all_data/train/val/test` files matched the reference set-wise.

## Dataset audit summary
| target   |   n_after_smiles_dedup |   n_active_total |   n_inactive_total |   train_n |   val_n |   test_n |   test_positive_prevalence_or_pr_baseline |
|:---------|-----------------------:|-----------------:|-------------------:|----------:|--------:|---------:|------------------------------------------:|
| EGFR     |                   6397 |             5757 |                640 |      5178 |     670 |      549 |                                  0.925319 |
| ESR1     |                   2812 |             2425 |                387 |      2302 |     256 |      254 |                                  0.84252  |
| AKT1     |                   2651 |             2463 |                188 |      2281 |     168 |      202 |                                  0.930693 |
| AR       |                   1795 |             1701 |                 94 |      1458 |     175 |      162 |                                  0.944444 |
| DPP4     |                   3799 |             3552 |                247 |      3073 |     375 |      351 |                                  0.962963 |
| PPARA    |                   1245 |             1058 |                187 |      1028 |      95 |      122 |                                  0.795082 |
| AChE     |                   3972 |             2871 |               1101 |      3108 |     529 |      335 |                                  0.737313 |
| MAOB     |                   3035 |             2005 |               1030 |      2457 |     319 |      259 |                                  0.579151 |
| COX2     |                   2867 |             2262 |                605 |      2156 |     425 |      286 |                                  0.765734 |
| HSP90AA1 |                   1216 |             1099 |                117 |       944 |     107 |      165 |                                  0.90303  |
| ADRB1    |                    607 |              506 |                101 |       455 |      81 |       71 |                                  0.760563 |

## Notes
- The default settings intentionally reproduce the original deposited datasets. They include `Km` because the original SQL query did. For a stricter sensitivity analysis, rerun with `--activity-types IC50,EC50,Ki,Kd`.
- The full raw ChEMBL export requires the local ChEMBL 35 SQLite database. If only `chembl_smis_pic50_processed.csv` is available, the target datasets can be reproduced, but the upstream SQL extraction cannot be independently rerun in the current environment.
