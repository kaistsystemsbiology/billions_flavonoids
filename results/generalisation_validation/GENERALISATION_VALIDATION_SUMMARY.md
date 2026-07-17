# Generalisation validation summary

## Similarity-stratified Chemprop validation

Test compounds were binned by maximum Morgan-fingerprint Tanimoto similarity to the corresponding target-specific training set. Chemprop performance was then recalculated within each bin.

| similarity_bin   |   target_bins |   total_n |   median_normalized_auprc |   median_auroc |
|:-----------------|--------------:|----------:|--------------------------:|---------------:|
| <0.30            |            11 |        85 |                     0.171 |          0.505 |
| 0.30-0.50        |            11 |       317 |                     0.583 |          0.731 |
| 0.50-0.70        |            11 |      1003 |                     0.865 |          0.91  |
| >=0.70           |            11 |      1351 |                     0.941 |          0.945 |


### Selected target pairs

| target   | similarity_bin   |   n |   positives |   negatives |   prevalence |   auroc |   auprc |   normalized_auprc |     mcc |
|:---------|:-----------------|----:|------------:|------------:|-------------:|--------:|--------:|-------------------:|--------:|
| AChE     | <0.30            |  11 |           5 |           6 |        0.455 |   0.367 |   0.443 |             -0.021 |  -0.311 |
| AChE     | 0.30-0.50        |  62 |          28 |          34 |        0.452 |   0.685 |   0.724 |              0.497 |   0.152 |
| AChE     | 0.50-0.70        |  89 |          70 |          19 |        0.787 |   0.965 |   0.99  |              0.954 |   0.757 |
| AChE     | >=0.70           | 173 |         144 |          29 |        0.832 |   0.967 |   0.993 |              0.957 |   0.71  |
| AR       | <0.30            |   6 |           6 |           0 |        1     | nan     | nan     |            nan     | nan     |
| AR       | 0.30-0.50        |  18 |          18 |           0 |        1     | nan     | nan     |            nan     | nan     |
| AR       | 0.50-0.70        |  93 |          89 |           4 |        0.957 |   0.938 |   0.997 |              0.927 |   0.492 |
| AR       | >=0.70           |  45 |          40 |           5 |        0.889 |   1     |   1     |              1     |   0.426 |
| COX2     | <0.30            |  15 |          11 |           4 |        0.733 |   0.682 |   0.892 |              0.594 |   0.443 |
| COX2     | 0.30-0.50        |  60 |          37 |          23 |        0.617 |   0.591 |   0.649 |              0.085 |   0.424 |
| COX2     | 0.50-0.70        | 145 |         121 |          24 |        0.834 |   0.858 |   0.958 |              0.749 |   0.51  |
| COX2     | >=0.70           |  66 |          50 |          16 |        0.758 |   0.83  |   0.891 |              0.549 |   0.548 |
| EGFR     | <0.30            |  15 |           6 |           9 |        0.4   |   0.426 |   0.472 |              0.12  |  -0.431 |
| EGFR     | 0.30-0.50        |  32 |          23 |           9 |        0.719 |   0.657 |   0.797 |              0.279 |   0.276 |
| EGFR     | 0.50-0.70        | 166 |         145 |          21 |        0.873 |   0.914 |   0.983 |              0.865 |   0.735 |
| EGFR     | >=0.70           | 336 |         334 |           2 |        0.994 |   0.996 |   1     |              0.996 |   0.497 |
| MAOB     | <0.30            |   5 |           3 |           2 |        0.6   |   0.667 |   0.806 |              0.514 |  -0.167 |
| MAOB     | 0.30-0.50        |  53 |          22 |          31 |        0.415 |   0.812 |   0.807 |              0.669 |   0.369 |
| MAOB     | 0.50-0.70        | 115 |          73 |          42 |        0.635 |   0.785 |   0.827 |              0.527 |   0.444 |
| MAOB     | >=0.70           |  86 |          52 |          34 |        0.605 |   0.943 |   0.952 |              0.878 |   0.814 |


Interpretation: Chemprop ranking performance was strongest for compounds closer to the training distribution. Median normalized AUPRC increased from 0.171 in the <0.30 bin to 0.941 in the >=0.70 bin, supporting an applicability-domain-limited interpretation of model scores.


## Flavonoid-like holdout validation

ChEMBL compounds were classified as flavonoid-like if they matched broad flavonoid-core SMARTS patterns or had maximum Tanimoto similarity >= 0.50 to the 1,146-flavonoid inference library. Flavonoid-like compounds were withheld as target-specific holdout sets. Fingerprint-based baseline models were trained on non-flavonoid-like compounds and tested on the flavonoid-like holdout sets.

| target   |   all_n |   holdout_n |   holdout_pos |   holdout_neg |   holdout_prevalence |   train_pool_n |   train_pool_pos |   train_pool_neg | status                                   |
|:---------|--------:|------------:|--------------:|--------------:|---------------------:|---------------:|-----------------:|-----------------:|:-----------------------------------------|
| EGFR     |    6397 |          31 |            25 |             6 |                0.806 |           6366 |             5732 |              634 | ok                                       |
| ESR1     |    2812 |          62 |            53 |             9 |                0.855 |           2750 |             2372 |              378 | ok                                       |
| AKT1     |    2651 |           3 |             0 |             3 |                0     |           2648 |             2463 |              185 | insufficient_holdout_or_training_classes |
| AR       |    1795 |          11 |            10 |             1 |                0.909 |           1784 |             1691 |               93 | insufficient_holdout_or_training_classes |
| DPP4     |    3799 |          26 |             8 |            18 |                0.308 |           3773 |             3544 |              229 | ok                                       |
| PPARA    |    1245 |           9 |             5 |             4 |                0.556 |           1236 |             1053 |              183 | insufficient_holdout_or_training_classes |
| AChE     |    3972 |         187 |           133 |            54 |                0.711 |           3785 |             2738 |             1047 | ok                                       |
| MAOB     |    3035 |         287 |           210 |            77 |                0.732 |           2748 |             1795 |              953 | ok                                       |
| COX2     |    2867 |          38 |            21 |            17 |                0.553 |           2829 |             2241 |              588 | ok                                       |
| HSP90AA1 |    1216 |           1 |             1 |             0 |                1     |           1215 |             1098 |              117 | insufficient_holdout_or_training_classes |
| ADRB1    |     607 |           4 |             0 |             4 |                0     |            603 |              506 |               97 | insufficient_holdout_or_training_classes |


### Best fingerprint baseline per target by normalized AUPRC

| target   | model                                |   holdout_n |   holdout_pos |   holdout_neg |   auroc |   auprc |   normalized_auprc |   mcc |
|:---------|:-------------------------------------|------------:|--------------:|--------------:|--------:|--------:|-------------------:|------:|
| COX2     | MorganFP_RandomForest_balanced       |          38 |            21 |            17 |   0.994 |   0.996 |              0.99  | 0.894 |
| ESR1     | MorganFP_RandomForest_balanced       |          62 |            53 |             9 |   0.943 |   0.99  |              0.932 | 0     |
| AChE     | MorganFP_RandomForest_balanced       |         187 |           133 |            54 |   0.768 |   0.896 |              0.641 | 0.42  |
| MAOB     | MorganFP_LogisticRegression_balanced |         287 |           210 |            77 |   0.745 |   0.892 |              0.598 | 0.337 |
| EGFR     | MorganFP_RandomForest_balanced       |          31 |            25 |             6 |   0.68  |   0.91  |              0.533 | 0.289 |
| DPP4     | MorganFP_LinearSVM_SGD_balanced      |          26 |             8 |            18 |   0.569 |   0.532 |              0.324 | 0.178 |


Interpretation: Six targets had enough flavonoid-like holdout positives and negatives for evaluation (EGFR, ESR1, DPP4, AChE, MAOB and COX2). Fingerprint baselines showed target-dependent generalisation to flavonoid-like holdouts. Results were strong for COX2, ESR1, AChE and MAOB, moderate for EGFR and weak for DPP4. AR, AKT1, PPARA, HSP90AA1 and ADRB1 lacked sufficient class representation in the flavonoid-like holdout set and should be reported as insufficient rather than interpreted.
