from pathlib import Path
import argparse

import numpy as np
import pandas as pd


BASELINE_MODELS = [
    "Dummy_prevalence",
    "MorganFP_LogisticRegression_balanced",
    "MorganFP_RandomForest_balanced",
    "MorganFP_LinearSVM_balanced",
    "LabelShuffled_LogisticRegression",
]

FIGURE_COLUMNS = {
    "Dummy_prevalence": "Dummy normalized AUPRC",
    "MorganFP_LogisticRegression_balanced": "LR normalized AUPRC",
    "MorganFP_RandomForest_balanced": "RF normalized AUPRC",
    "MorganFP_LinearSVM_balanced": "SVM normalized AUPRC",
    "LabelShuffled_LogisticRegression": "Shuffled normalized AUPRC",
}


def numeric_values(dataframe: pd.DataFrame, column: str) -> np.ndarray:
    return pd.to_numeric(
        dataframe[column],
        errors="coerce",
    ).to_numpy(float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reference",
        default="results/model_evaluation/model_benchmark_11_targets.csv",
    )
    parser.add_argument(
        "--reproduced",
        default="results/baseline_models_fig5_check/baseline_model_metrics_11_targets.csv",
    )
    parser.add_argument(
        "--fig5b",
        default="results/figure_source_data/fig5b_class_balance_benchmark.csv",
    )
    parser.add_argument(
        "--continuous-tolerance",
        type=float,
        default=5e-4,
    )
    args = parser.parse_args()

    reference = pd.read_csv(args.reference)
    reproduced = pd.read_csv(args.reproduced)
    fig5b = pd.read_csv(args.fig5b)

    reference = reference[
        reference["model"].isin(BASELINE_MODELS)
    ].copy()
    reproduced = reproduced[
        reproduced["model"].isin(BASELINE_MODELS)
    ].copy()

    keys = ["target", "model"]
    reference = reference.sort_values(keys).reset_index(drop=True)
    reproduced = reproduced.sort_values(keys).reset_index(drop=True)

    if len(reference) != 55 or len(reproduced) != 55:
        raise SystemExit(
            "FAILED: expected 55 baseline/control rows in both tables."
        )

    if not reference[keys].equals(reproduced[keys]):
        missing = reference[keys].merge(
            reproduced[keys],
            on=keys,
            how="outer",
            indicator=True,
        )
        print(missing[missing["_merge"] != "both"].to_string(index=False))
        raise SystemExit("FAILED: target/model rows differ.")

    exact_columns = [
        "n",
        "positives",
        "negatives",
        "prevalence",
        "pr_auc_baseline",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "mcc",
    ]
    topk_columns = [
        "precision_at_20",
        "enrichment_factor_at_20",
    ]
    continuous_columns = [
        "auroc",
        "auprc",
        "normalized_auprc",
    ]

    failed = []

    print("=== Exact checks ===")
    for column in exact_columns:
        if column not in reference.columns or column not in reproduced.columns:
            print(f"FAIL  {column}: missing column")
            failed.append(column)
            continue

        ok = np.allclose(
            numeric_values(reference, column),
            numeric_values(reproduced, column),
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        )
        print(f"{'OK' if ok else 'FAIL'}  {column}")
        if not ok:
            failed.append(column)

    print("\n=== Top-k checks ===")

    non_dummy_mask = ~reference["model"].eq(
        "Dummy_prevalence"
    )

    # Top-k values must remain exact for models that produce
    # non-constant ranking scores.
    for column in topk_columns:
        reference_values = numeric_values(
            reference.loc[non_dummy_mask],
            column,
        )
        reproduced_values = numeric_values(
            reproduced.loc[non_dummy_mask],
            column,
        )

        ok = np.allclose(
            reference_values,
            reproduced_values,
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        )

        print(
            f"{'OK' if ok else 'FAIL'}  "
            f"{column} for non-dummy models"
        )

        if not ok:
            failed.append(column)

    # DummyClassifier assigns the same score to every test
    # compound. Precision@20 is therefore not uniquely defined:
    # any selection among tied compounds is valid.
    dummy_reference = reference[
        reference["model"].eq("Dummy_prevalence")
    ].copy()

    dummy_reproduced = reproduced[
        reproduced["model"].eq("Dummy_prevalence")
    ].copy()

    dummy = dummy_reference.merge(
        dummy_reproduced,
        on=["target", "model"],
        suffixes=("_reference", "_reproduced"),
        validate="one_to_one",
    )

    for _, row in dummy.iterrows():
        target = row["target"]
        n = int(row["n_reference"])
        positives = int(row["positives_reference"])
        negatives = int(row["negatives_reference"])
        prevalence = float(row["prevalence_reference"])
        k = min(20, n)

        minimum_positives = max(0, k - negatives)
        maximum_positives = min(k, positives)

        minimum_precision = minimum_positives / k
        maximum_precision = maximum_positives / k

        minimum_enrichment = (
            minimum_precision / prevalence
            if prevalence > 0
            else np.nan
        )
        maximum_enrichment = (
            maximum_precision / prevalence
            if prevalence > 0
            else np.nan
        )

        reference_precision = float(
            row["precision_at_20_reference"]
        )
        reproduced_precision = float(
            row["precision_at_20_reproduced"]
        )
        reference_enrichment = float(
            row["enrichment_factor_at_20_reference"]
        )
        reproduced_enrichment = float(
            row["enrichment_factor_at_20_reproduced"]
        )

        precision_ok = (
            minimum_precision - 1e-12
            <= reference_precision
            <= maximum_precision + 1e-12
            and minimum_precision - 1e-12
            <= reproduced_precision
            <= maximum_precision + 1e-12
        )

        enrichment_ok = (
            minimum_enrichment - 1e-12
            <= reference_enrichment
            <= maximum_enrichment + 1e-12
            and minimum_enrichment - 1e-12
            <= reproduced_enrichment
            <= maximum_enrichment + 1e-12
        )

        internal_ok = (
            np.isclose(
                reference_enrichment,
                reference_precision / prevalence,
                rtol=0,
                atol=1e-12,
            )
            and np.isclose(
                reproduced_enrichment,
                reproduced_precision / prevalence,
                rtol=0,
                atol=1e-12,
            )
        )

        ok = precision_ok and enrichment_ok and internal_ok

        print(
            f"{'OK' if ok else 'FAIL'}  "
            f"{target} / Dummy_prevalence: "
            f"precision range "
            f"[{minimum_precision:.3f}, "
            f"{maximum_precision:.3f}]"
        )

        if not ok:
            failed.append(
                f"{target}_Dummy_topk"
            )

    print("\n=== Continuous-metric checks ===")
    for column in continuous_columns:
        if column not in reference.columns or column not in reproduced.columns:
            print(f"FAIL  {column}: missing column")
            failed.append(column)
            continue

        reference_values = numeric_values(reference, column)
        reproduced_values = numeric_values(reproduced, column)
        finite = np.isfinite(reference_values) & np.isfinite(
            reproduced_values
        )
        max_difference = (
            float(
                np.max(
                    np.abs(
                        reference_values[finite]
                        - reproduced_values[finite]
                    )
                )
            )
            if finite.any()
            else 0.0
        )
        ok = np.allclose(
            reference_values,
            reproduced_values,
            rtol=0,
            atol=args.continuous_tolerance,
            equal_nan=True,
        )
        print(
            f"{'OK' if ok else 'FAIL'}  {column}: "
            f"max_abs_diff={max_difference:.8g}"
        )
        if not ok:
            failed.append(column)

    print("\n=== Fig. 5b checks ===")
    canonical_wide = (
        reference.pivot(
            index="target",
            columns="model",
            values="normalized_auprc",
        )
        .rename(columns=FIGURE_COLUMNS)
    )
    reproduced_wide = (
        reproduced.pivot(
            index="target",
            columns="model",
            values="normalized_auprc",
        )
        .rename(columns=FIGURE_COLUMNS)
    )

    figure = fig5b.set_index("Target")
    for model, figure_column in FIGURE_COLUMNS.items():
        canonical_values = canonical_wide.loc[
            figure.index,
            figure_column,
        ].to_numpy(float)
        figure_values = pd.to_numeric(
            figure[figure_column],
            errors="coerce",
        ).to_numpy(float)
        reproduced_values = reproduced_wide.loc[
            figure.index,
            figure_column,
        ].to_numpy(float)

        canonical_ok = np.allclose(
            canonical_values,
            figure_values,
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        )
        reproduced_ok = np.allclose(
            reproduced_values,
            figure_values,
            rtol=0,
            atol=args.continuous_tolerance,
            equal_nan=True,
        )
        print(
            f"{'OK' if canonical_ok and reproduced_ok else 'FAIL'}  "
            f"{model}: canonical_exact={canonical_ok}, "
            f"reproduced_within_tolerance={reproduced_ok}"
        )
        if not canonical_ok or not reproduced_ok:
            failed.append(model)

    if failed:
        raise SystemExit(
            "\nFAILED: Fig. 5 baseline reproduction checks failed: "
            + ", ".join(sorted(set(failed)))
        )

    print(
        "\nPASS: the RF80 + LinearSVC baseline implementation "
        "reproduces the manuscript benchmark within numerical tolerance, "
        "and the deposited Fig. 5b values exactly match the canonical "
        "benchmark."
    )


if __name__ == "__main__":
    main()
