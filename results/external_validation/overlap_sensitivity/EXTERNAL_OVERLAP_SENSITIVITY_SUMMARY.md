# External exact-overlap sensitivity summary

This analysis compares the primary external validation, which removes exact canonical-SMILES overlap with the ChEMBL training set, with a stricter sensitivity analysis that removes exact overlap with all ChEMBL-derived records for the corresponding target (train, validation and test/all_data).

## Preparation status
| target   | overlap_removal                    | status   |   input_records |   prepared_records |   positives |   negatives |   exact_overlap_removed |   exact_train_overlap_removed |
|:---------|:-----------------------------------|:---------|----------------:|-------------------:|------------:|------------:|------------------------:|------------------------------:|
| AR       | training_set_exact_overlap_removed | ok       |            2446 |               1266 |         984 |         282 |                    1180 |                          1180 |
| EGFR     | training_set_exact_overlap_removed | ok       |           12802 |               8352 |        6583 |        1769 |                    4450 |                          4450 |
| COX2     | training_set_exact_overlap_removed | ok       |            4062 |               2043 |         929 |        1114 |                    2019 |                          2019 |
| MAOB     | training_set_exact_overlap_removed | ok       |            4332 |               2411 |         934 |        1477 |                    1921 |                          1921 |
| AChE     | training_set_exact_overlap_removed | ok       |            5095 |               2886 |        1198 |        1688 |                    2209 |                          2209 |
| AR       | all_chembl_exact_overlap_removed   | ok       |            2446 |                998 |         735 |         263 |                    1448 |                             0 |
| EGFR     | all_chembl_exact_overlap_removed   | ok       |           12802 |               7307 |        5604 |        1703 |                    5495 |                             0 |
| COX2     | all_chembl_exact_overlap_removed   | ok       |            4062 |               1377 |         393 |         984 |                    2685 |                             0 |
| MAOB     | all_chembl_exact_overlap_removed   | ok       |            4332 |               1932 |         643 |        1289 |                    2400 |                             0 |
| AChE     | all_chembl_exact_overlap_removed   | ok       |            5095 |               2232 |         718 |        1514 |                    2863 |                             0 |

## Chemprop external-validation metrics
| target   | model                  | overlap_removal                    |    n |   positives |   negatives |   prevalence |    auroc |    auprc |   normalized_auprc |      mcc |
|:---------|:-----------------------|:-----------------------------------|-----:|------------:|------------:|-------------:|---------:|---------:|-------------------:|---------:|
| AR       | Chemprop_MPNN_ensemble | training_set_exact_overlap_removed | 1266 |         984 |         282 |     0.777251 | 0.88961  | 0.959415 |          0.817798  | 0.33303  |
| EGFR     | Chemprop_MPNN_ensemble | training_set_exact_overlap_removed | 8352 |        6583 |        1769 |     0.788194 | 0.73768  | 0.902006 |          0.537341  | 0.30815  |
| COX2     | Chemprop_MPNN_ensemble | training_set_exact_overlap_removed | 2043 |         929 |        1114 |     0.454723 | 0.671022 | 0.628533 |          0.318755  | 0.185826 |
| MAOB     | Chemprop_MPNN_ensemble | training_set_exact_overlap_removed | 2411 |         934 |        1477 |     0.387391 | 0.861605 | 0.780368 |          0.641482  | 0.527796 |
| AChE     | Chemprop_MPNN_ensemble | training_set_exact_overlap_removed | 2886 |        1198 |        1688 |     0.415107 | 0.86245  | 0.79195  |          0.644293  | 0.518974 |
| AR       | Chemprop_MPNN_ensemble | all_chembl_exact_overlap_removed   |  998 |         735 |         263 |     0.736473 | 0.87708  | 0.941934 |          0.779659  | 0.318703 |
| EGFR     | Chemprop_MPNN_ensemble | all_chembl_exact_overlap_removed   | 7307 |        5604 |        1703 |     0.766936 | 0.718497 | 0.8823   |          0.494988  | 0.293819 |
| COX2     | Chemprop_MPNN_ensemble | all_chembl_exact_overlap_removed   | 1377 |         393 |         984 |     0.285403 | 0.537291 | 0.328201 |          0.0598907 | 0.01802  |
| MAOB     | Chemprop_MPNN_ensemble | all_chembl_exact_overlap_removed   | 1932 |         643 |        1289 |     0.332816 | 0.871214 | 0.759095 |          0.638923  | 0.523303 |
| AChE     | Chemprop_MPNN_ensemble | all_chembl_exact_overlap_removed   | 2232 |         718 |        1514 |     0.321685 | 0.863401 | 0.714188 |          0.578644  | 0.488748 |
