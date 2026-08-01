from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


DEFAULT_TARGETS = [
    "EGFR",
    "ESR1",
    "AKT1",
    "AR",
    "DPP4",
    "PPARA",
    "AChE",
    "MAOB",
    "COX2",
    "HSP90AA1",
    "ADRB1",
]

MODEL_ORDER = [
    "Chemprop_MPNN",
    "Dummy_prevalence",
    "LabelShuffled_LogisticRegression",
    "MorganFP_LinearSVM_balanced",
    "MorganFP_LogisticRegression_balanced",
    "MorganFP_RandomForest_balanced",
]

BASELINE_MODELS = MODEL_ORDER[1:]

OUTPUT_COLUMNS = [
    "n",
    "positives",
    "negatives",
    "prevalence",
    "pr_auc_baseline",
    "auroc",
    "auprc",
    "normalized_auprc",
    "precision_at_20",
    "enrichment_factor_at_20",
    "accuracy",
    "balanced_accuracy",
    "f1",
    "mcc",
    "target",
    "model",
    "score_type",
    "auprc_ci_low",
    "auprc_ci_high",
    "auroc_ci_low",
    "auroc_ci_high",
]


def read_targets(path: Path | None) -> List[str]:
    if path is None:
        return DEFAULT_TARGETS

    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".csv":
        dataframe = pd.read_csv(path)
        for column in ["target", "target_name", "name"]:
            if column in dataframe.columns:
                return [
                    str(value)
                    for value in dataframe[column].dropna().tolist()
                ]
        return [
            str(value)
            for value in dataframe.iloc[:, 0].dropna().tolist()
        ]

    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def precision_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int,
) -> float:
    if len(y_true) == 0:
        return float("nan")

    k = min(k, len(y_true))
    order = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true[order]))


def enrichment_factor_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int,
) -> float:
    prevalence = float(np.mean(y_true)) if len(y_true) else float("nan")

    if not np.isfinite(prevalence) or prevalence <= 0:
        return float("nan")

    return precision_at_k(y_true, scores, k) / prevalence


def calculate_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    top_k: int,
) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)

    if len(y_true) != len(scores):
        raise ValueError(
            f"Label/score length mismatch: {len(y_true)} vs {len(scores)}"
        )

    if len(y_true) == 0:
        raise ValueError("Cannot calculate metrics for an empty test set.")

    predicted = (scores >= threshold).astype(int)
    prevalence = float(np.mean(y_true))

    output: Dict[str, float] = {
        "n": int(len(y_true)),
        "positives": int(np.sum(y_true == 1)),
        "negatives": int(np.sum(y_true == 0)),
        "prevalence": prevalence,
        "pr_auc_baseline": prevalence,
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision_at_20": precision_at_k(
            y_true,
            scores,
            top_k,
        ),
        "enrichment_factor_at_20": enrichment_factor_at_k(
            y_true,
            scores,
            top_k,
        ),
    }

    if len(np.unique(y_true)) > 1:
        output["auroc"] = float(roc_auc_score(y_true, scores))
        output["auprc"] = float(
            average_precision_score(y_true, scores)
        )
        output["balanced_accuracy"] = float(
            balanced_accuracy_score(y_true, predicted)
        )
        output["f1"] = float(
            f1_score(y_true, predicted, zero_division=0)
        )
        output["mcc"] = float(
            matthews_corrcoef(y_true, predicted)
        )
    else:
        output["auroc"] = float("nan")
        output["auprc"] = float("nan")
        output["balanced_accuracy"] = float("nan")
        output["f1"] = float("nan")
        output["mcc"] = float("nan")

    if np.isfinite(output["auprc"]) and prevalence < 1:
        output["normalized_auprc"] = float(
            (output["auprc"] - prevalence)
            / (1 - prevalence)
        )
    else:
        output["normalized_auprc"] = float("nan")

    return output


def bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric_function,
    iterations: int,
    seed: int,
) -> Tuple[float, float]:
    if iterations <= 0:
        return float("nan"), float("nan")

    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    random_generator = np.random.default_rng(seed)
    values: List[float] = []
    n = len(y_true)

    for _ in range(iterations):
        indices = random_generator.integers(
            0,
            n,
            size=n,
        )

        if len(np.unique(y_true[indices])) < 2:
            continue

        values.append(
            float(
                metric_function(
                    y_true[indices],
                    scores[indices],
                )
            )
        )

    if not values:
        return float("nan"), float("nan")

    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    )


def build_chemprop_metrics(
    predictions: pd.DataFrame,
    targets: List[str],
    top_k: int,
    bootstrap_iterations: int,
    bootstrap_seed: int,
) -> pd.DataFrame:
    required = {
        "target",
        "test_row_index",
        "label",
        "mean_score",
    }

    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(
            f"Chemprop predictions are missing columns: {missing}"
        )

    rows = []

    for target in targets:
        subset = (
            predictions[
                predictions["target"].astype(str).eq(target)
            ]
            .sort_values(
                "test_row_index",
                kind="mergesort",
            )
            .reset_index(drop=True)
        )

        if subset.empty:
            raise ValueError(
                f"No Chemprop test predictions found for {target}."
            )

        if subset["test_row_index"].duplicated().any():
            raise ValueError(
                f"Duplicate Chemprop test_row_index values for {target}."
            )

        y_true = subset["label"].astype(int).to_numpy()
        scores = pd.to_numeric(
            subset["mean_score"],
            errors="raise",
        ).to_numpy(float)

        metric = calculate_metrics(
            y_true,
            scores,
            threshold=0.5,
            top_k=top_k,
        )

        auprc_low, auprc_high = bootstrap_ci(
            y_true,
            scores,
            average_precision_score,
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
        )

        auroc_low, auroc_high = bootstrap_ci(
            y_true,
            scores,
            roc_auc_score,
            iterations=bootstrap_iterations,
            seed=bootstrap_seed + 1,
        )

        metric.update(
            {
                "target": target,
                "model": "Chemprop_MPNN",
                "score_type": "ensemble_mean",
                "auprc_ci_low": auprc_low,
                "auprc_ci_high": auprc_high,
                "auroc_ci_low": auroc_low,
                "auroc_ci_high": auroc_high,
            }
        )
        rows.append(metric)

    return pd.DataFrame(rows)


def normalise_baseline_metrics(
    metrics: pd.DataFrame,
    targets: List[str],
) -> pd.DataFrame:
    required = {
        "target",
        "model",
        "n",
        "positives",
        "negatives",
        "prevalence",
        "pr_auc_baseline",
        "auroc",
        "auprc",
        "normalized_auprc",
        "precision_at_20",
        "enrichment_factor_at_20",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "mcc",
    }

    missing = sorted(required - set(metrics.columns))
    if missing:
        raise ValueError(
            f"Baseline metrics are missing columns: {missing}"
        )

    baseline = metrics[
        metrics["model"].isin(BASELINE_MODELS)
    ].copy()

    expected_keys = {
        (target, model)
        for target in targets
        for model in BASELINE_MODELS
    }

    observed_keys = set(
        zip(
            baseline["target"].astype(str),
            baseline["model"].astype(str),
        )
    )

    if observed_keys != expected_keys:
        missing_keys = sorted(expected_keys - observed_keys)
        unexpected_keys = sorted(observed_keys - expected_keys)
        raise ValueError(
            "Baseline target/model rows differ from the expected "
            f"11 × 5 set. Missing={missing_keys}; "
            f"unexpected={unexpected_keys}"
        )

    if baseline.duplicated(["target", "model"]).any():
        raise ValueError(
            "Duplicate target/model rows were found in baseline metrics."
        )

    score_type_map = {
        "Dummy_prevalence": "proba",
        "MorganFP_LogisticRegression_balanced": "proba",
        "MorganFP_RandomForest_balanced": "proba",
        "MorganFP_LinearSVM_balanced": "decision",
        "LabelShuffled_LogisticRegression": "proba_shuffled",
    }

    baseline["score_type"] = (
        baseline["model"].map(score_type_map)
    )

    for column in [
        "auprc_ci_low",
        "auprc_ci_high",
        "auroc_ci_low",
        "auroc_ci_high",
    ]:
        if column not in baseline.columns:
            baseline[column] = np.nan

    return baseline[OUTPUT_COLUMNS].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--chemprop-predictions",
        default=(
            "results/generalisation_validation/"
            "chemprop_test_predictions_11_targets.csv"
        ),
    )
    parser.add_argument(
        "--baseline-metrics",
        default=(
            "results/baseline_models/"
            "baseline_model_metrics_11_targets.csv"
        ),
    )
    parser.add_argument(
        "--targets-file",
        default="config/manuscript_targets.txt",
    )
    parser.add_argument(
        "--output",
        default=(
            "results/model_evaluation/"
            "model_benchmark_11_targets.reproduced.csv"
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=0,
    )
    args = parser.parse_args()

    targets = read_targets(Path(args.targets_file))
    chemprop_predictions = pd.read_csv(
        args.chemprop_predictions
    )
    baseline_metrics = pd.read_csv(
        args.baseline_metrics
    )

    chemprop = build_chemprop_metrics(
        chemprop_predictions,
        targets=targets,
        top_k=args.top_k,
        bootstrap_iterations=args.bootstrap_iterations,
        bootstrap_seed=args.bootstrap_seed,
    )

    baseline = normalise_baseline_metrics(
        baseline_metrics,
        targets=targets,
    )

    benchmark = pd.concat(
        [
            chemprop[OUTPUT_COLUMNS],
            baseline[OUTPUT_COLUMNS],
        ],
        ignore_index=True,
    )

    expected_rows = len(targets) * len(MODEL_ORDER)

    if len(benchmark) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} benchmark rows, "
            f"found {len(benchmark)}."
        )

    target_order = {
        target: index
        for index, target in enumerate(targets)
    }
    model_order = {
        model: index
        for index, model in enumerate(MODEL_ORDER)
    }

    benchmark["_target_order"] = (
        benchmark["target"].map(target_order)
    )
    benchmark["_model_order"] = (
        benchmark["model"].map(model_order)
    )

    if (
        benchmark["_target_order"].isna().any()
        or benchmark["_model_order"].isna().any()
    ):
        raise ValueError(
            "Unexpected target or model label in the benchmark."
        )

    benchmark = (
        benchmark
        .sort_values(
            ["_target_order", "_model_order"],
            kind="mergesort",
        )
        .drop(
            columns=[
                "_target_order",
                "_model_order",
            ]
        )
        .reset_index(drop=True)
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    benchmark.to_csv(output, index=False)

    print(f"Wrote {output}")
    print(
        f"Rows: {len(benchmark)}; "
        f"targets: {benchmark['target'].nunique()}; "
        f"models: {benchmark['model'].nunique()}"
    )


if __name__ == "__main__":
    main()
