from __future__ import annotations

import argparse
import gc
import json
import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.svm import LinearSVC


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


@dataclass
class FingerprintConfig:
    radius: int = 2
    n_bits: int = 2048


def read_targets(path: str | None) -> List[str]:
    if path is None:
        return DEFAULT_TARGETS
    target_path = Path(path)
    if not target_path.exists():
        raise FileNotFoundError(f"Target file not found: {target_path}")
    if target_path.suffix.lower() == ".csv":
        dataframe = pd.read_csv(target_path)
        for column in ["target", "target_name", "name"]:
            if column in dataframe.columns:
                return [str(value) for value in dataframe[column].dropna().tolist()]
        return [str(value) for value in dataframe.iloc[:, 0].dropna().tolist()]
    return [
        line.strip()
        for line in target_path.read_text().splitlines()
        if line.strip()
    ]


def smiles_to_mol(smiles: str):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def fingerprint_matrix(
    smiles: Iterable[str],
    config: FingerprintConfig,
) -> Tuple[np.ndarray, List[int]]:
    smiles = list(smiles)
    arrays: List[np.ndarray] = []
    invalid_indices: List[int] = []

    for row_index, smiles_value in enumerate(smiles):
        molecule = smiles_to_mol(smiles_value)
        if molecule is None:
            invalid_indices.append(row_index)
            arrays.append(
                np.zeros(config.n_bits, dtype=np.int8)
            )
            continue

        fingerprint = AllChem.GetMorganFingerprintAsBitVect(
            molecule,
            config.radius,
            nBits=config.n_bits,
        )
        array = np.zeros(config.n_bits, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fingerprint, array)
        arrays.append(array)

    return np.vstack(arrays), invalid_indices


def precision_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int = 20,
) -> float:
    if len(y_true) == 0:
        return float("nan")
    k = min(k, len(y_true))
    order = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true[order]))


def enrichment_factor_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int = 20,
) -> float:
    prevalence = float(np.mean(y_true))
    if prevalence <= 0 or math.isnan(prevalence):
        return float("nan")
    return precision_at_k(y_true, scores, k=k) / prevalence


def calculate_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    k: int = 20,
) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    predicted = (scores >= threshold).astype(int)
    prevalence = float(np.mean(y_true)) if len(y_true) else float("nan")

    output: Dict[str, float] = {
        "n": int(len(y_true)),
        "positives": int(np.sum(y_true == 1)),
        "negatives": int(np.sum(y_true == 0)),
        "prevalence": prevalence,
        "pr_auc_baseline": prevalence,
        "accuracy": (
            float(accuracy_score(y_true, predicted))
            if len(y_true)
            else float("nan")
        ),
        "balanced_accuracy": (
            float(balanced_accuracy_score(y_true, predicted))
            if len(np.unique(y_true)) > 1
            else float("nan")
        ),
        "f1": (
            float(f1_score(y_true, predicted, zero_division=0))
            if len(y_true)
            else float("nan")
        ),
        "mcc": (
            float(matthews_corrcoef(y_true, predicted))
            if len(np.unique(y_true)) > 1
            else float("nan")
        ),
        "precision_at_20": precision_at_k(y_true, scores, k=k),
        "enrichment_factor_at_20": enrichment_factor_at_k(
            y_true,
            scores,
            k=k,
        ),
    }

    if len(np.unique(y_true)) > 1:
        output["auroc"] = float(roc_auc_score(y_true, scores))
        output["auprc"] = float(average_precision_score(y_true, scores))
    else:
        output["auroc"] = float("nan")
        output["auprc"] = float("nan")

    if prevalence < 1 and not math.isnan(output["auprc"]):
        output["normalized_auprc"] = float(
            (output["auprc"] - prevalence) / (1 - prevalence)
        )
    else:
        output["normalized_auprc"] = float("nan")

    return output


def bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric_function,
    n_bootstrap: int,
    seed: int,
) -> Tuple[float, float]:
    if n_bootstrap <= 0:
        return float("nan"), float("nan")

    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    random_generator = np.random.default_rng(seed)
    values: List[float] = []
    n = len(y_true)

    for _ in range(n_bootstrap):
        indices = random_generator.integers(0, n, size=n)
        if len(np.unique(y_true[indices])) < 2:
            continue
        try:
            values.append(
                float(metric_function(y_true[indices], scores[indices]))
            )
        except Exception:
            continue

    if not values:
        return float("nan"), float("nan")

    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    )


def build_models(
    random_seed: int,
    rf_n_estimators: int,
    model_names: List[str],
):
    available = {
        "Dummy_prevalence": DummyClassifier(
            strategy="prior",
        ),
        "MorganFP_LogisticRegression_balanced": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=random_seed,
        ),
        "MorganFP_RandomForest_balanced": RandomForestClassifier(
            n_estimators=rf_n_estimators,
            class_weight="balanced_subsample",
            random_state=random_seed,
            n_jobs=1,
            min_samples_leaf=1,
        ),
        "MorganFP_LinearSVM_balanced": LinearSVC(
            class_weight="balanced",
            random_state=random_seed,
            max_iter=10000,
            dual=True,
        ),
    }
    return {
        name: available[name]
        for name in model_names
        if name in available
    }


def score_model(model, matrix) -> Tuple[np.ndarray, str, float]:
    if hasattr(model, "predict_proba"):
        return (
            np.asarray(model.predict_proba(matrix)[:, 1], dtype=float),
            "probability",
            0.5,
        )
    if hasattr(model, "decision_function"):
        return (
            np.asarray(model.decision_function(matrix), dtype=float),
            "decision",
            0.0,
        )
    raise ValueError(f"Cannot obtain scores from model type {type(model)}")


def read_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    dataframe = pd.read_csv(path)
    if "smiles" not in dataframe.columns or "label" not in dataframe.columns:
        raise ValueError(
            f"Expected columns 'smiles' and 'label' in {path}; "
            f"found {dataframe.columns.tolist()}"
        )
    return dataframe.copy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Morgan-fingerprint baseline models."
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed/chembl_target_datasets",
    )
    parser.add_argument(
        "--targets-file",
        default="config/manuscript_targets.txt",
    )
    parser.add_argument(
        "--output-dir",
        default="results/baseline_models",
    )
    parser.add_argument(
        "--models-dir",
        default="models/baselines",
    )
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--n-bits", type=int, default=2048)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--bootstrap-iterations", type=int, default=0)
    parser.add_argument("--rf-n-estimators", type=int, default=80)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "Dummy_prevalence",
            "MorganFP_LogisticRegression_balanced",
            "MorganFP_RandomForest_balanced",
            "MorganFP_LinearSVM_balanced",
        ],
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    models_dir = Path(args.models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_models:
        models_dir.mkdir(parents=True, exist_ok=True)

    targets = read_targets(args.targets_file)
    fingerprint_config = FingerprintConfig(
        radius=args.radius,
        n_bits=args.n_bits,
    )
    metrics_rows: List[Dict[str, object]] = []
    prediction_rows: List[pd.DataFrame] = []
    invalid_rows: List[Dict[str, object]] = []
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    for target in targets:
        print(f"[baseline] {target}", flush=True)

        train_path = data_dir / target / "train.csv"
        test_path = data_dir / target / "test.csv"
        train = read_split(train_path)
        test = read_split(test_path)

        train_matrix, train_invalid = fingerprint_matrix(
            train["smiles"].astype(str),
            fingerprint_config,
        )
        test_matrix, test_invalid = fingerprint_matrix(
            test["smiles"].astype(str),
            fingerprint_config,
        )
        y_train = train["label"].astype(int).to_numpy()
        y_test = test["label"].astype(int).to_numpy()

        for row_index in train_invalid:
            invalid_rows.append(
                {
                    "target": target,
                    "split": "train",
                    "row_index": row_index,
                    "smiles": train.iloc[row_index]["smiles"],
                }
            )
        for row_index in test_invalid:
            invalid_rows.append(
                {
                    "target": target,
                    "split": "test",
                    "row_index": row_index,
                    "smiles": test.iloc[row_index]["smiles"],
                }
            )

        models = build_models(
            args.random_seed,
            args.rf_n_estimators,
            args.models,
        )

        for model_name, model in models.items():
            model.fit(train_matrix, y_train)
            scores, score_type, threshold = score_model(
                model,
                test_matrix,
            )
            metric = calculate_metrics(
                y_test,
                scores,
                threshold=threshold,
                k=args.top_k,
            )
            auprc_low, auprc_high = bootstrap_ci(
                y_test,
                scores,
                average_precision_score,
                args.bootstrap_iterations,
                args.random_seed,
            )
            auroc_low, auroc_high = bootstrap_ci(
                y_test,
                scores,
                roc_auc_score,
                args.bootstrap_iterations,
                args.random_seed + 1,
            )
            metric.update(
                {
                    "target": target,
                    "model": model_name,
                    "score_type": score_type,
                    "decision_threshold": threshold,
                    "fingerprint_radius": args.radius,
                    "fingerprint_n_bits": args.n_bits,
                    "random_seed": args.random_seed,
                    "auprc_ci_low": auprc_low,
                    "auprc_ci_high": auprc_high,
                    "auroc_ci_low": auroc_low,
                    "auroc_ci_high": auroc_high,
                }
            )
            metrics_rows.append(metric)

            prediction_columns = [
                column
                for column in ["smiles", "label", "pActivity"]
                if column in test.columns
            ]
            prediction = test[prediction_columns].copy()
            prediction.insert(0, "target", target)
            prediction.insert(1, "model", model_name)
            prediction.insert(
                2,
                "test_row_index",
                np.arange(len(test)),
            )
            prediction["score"] = scores
            prediction["decision_threshold"] = threshold
            prediction["predicted_label"] = (
                scores >= threshold
            ).astype(int)
            prediction_rows.append(prediction)

            if args.save_models:
                model_dir = models_dir / target
                model_dir.mkdir(parents=True, exist_ok=True)
                joblib.dump(
                    {
                        "model": model,
                        "model_name": model_name,
                        "target": target,
                        "fingerprint_config": asdict(
                            fingerprint_config
                        ),
                        "train_path": str(train_path),
                        "test_path": str(test_path),
                        "label_source": "label",
                        "score_type": score_type,
                        "decision_threshold": threshold,
                    },
                    model_dir / f"{model_name}.joblib",
                )

        shuffled_generator = np.random.default_rng(args.random_seed)
        shuffled_y_train = np.array(y_train, copy=True)
        shuffled_generator.shuffle(shuffled_y_train)
        shuffled_model_name = "LabelShuffled_LogisticRegression"
        shuffled_model = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=args.random_seed + 1,
        )
        shuffled_model.fit(train_matrix, shuffled_y_train)
        scores, score_type, threshold = score_model(
            shuffled_model,
            test_matrix,
        )
        metric = calculate_metrics(
            y_test,
            scores,
            threshold=threshold,
            k=args.top_k,
        )
        auprc_low, auprc_high = bootstrap_ci(
            y_test,
            scores,
            average_precision_score,
            args.bootstrap_iterations,
            args.random_seed,
        )
        auroc_low, auroc_high = bootstrap_ci(
            y_test,
            scores,
            roc_auc_score,
            args.bootstrap_iterations,
            args.random_seed + 1,
        )
        metric.update(
            {
                "target": target,
                "model": shuffled_model_name,
                "score_type": score_type,
                "decision_threshold": threshold,
                "fingerprint_radius": args.radius,
                "fingerprint_n_bits": args.n_bits,
                "random_seed": args.random_seed,
                "auprc_ci_low": auprc_low,
                "auprc_ci_high": auprc_high,
                "auroc_ci_low": auroc_low,
                "auroc_ci_high": auroc_high,
            }
        )
        metrics_rows.append(metric)

        prediction_columns = [
            column
            for column in ["smiles", "label", "pActivity"]
            if column in test.columns
        ]
        prediction = test[prediction_columns].copy()
        prediction.insert(0, "target", target)
        prediction.insert(1, "model", shuffled_model_name)
        prediction.insert(
            2,
            "test_row_index",
            np.arange(len(test)),
        )
        prediction["score"] = scores
        prediction["decision_threshold"] = threshold
        prediction["predicted_label"] = (
            scores >= threshold
        ).astype(int)
        prediction_rows.append(prediction)

        if args.save_models:
            model_dir = models_dir / target
            model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "model": shuffled_model,
                    "model_name": shuffled_model_name,
                    "target": target,
                    "fingerprint_config": asdict(
                        fingerprint_config
                    ),
                    "train_path": str(train_path),
                    "test_path": str(test_path),
                    "label_source": "shuffled-label negative control",
                    "score_type": score_type,
                    "decision_threshold": threshold,
                },
                model_dir / f"{shuffled_model_name}.joblib",
            )

        del (
            train,
            test,
            train_matrix,
            test_matrix,
            y_train,
            y_test,
            models,
            shuffled_model,
        )
        gc.collect()

    metrics_path = (
        output_dir / "baseline_model_metrics_11_targets.csv"
    )
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)

    predictions_path = (
        output_dir / "baseline_model_test_predictions_11_targets.csv"
    )
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        predictions_path,
        index=False,
    )

    invalid_path = output_dir / "baseline_model_invalid_smiles_log.csv"
    pd.DataFrame(
        invalid_rows,
        columns=["target", "split", "row_index", "smiles"],
    ).to_csv(invalid_path, index=False)

    metadata = {
        "targets": targets,
        "fingerprint_config": asdict(fingerprint_config),
        "models": args.models + [
            "LabelShuffled_LogisticRegression"
        ],
        "random_seed": args.random_seed,
        "bootstrap_iterations": args.bootstrap_iterations,
        "rf_n_estimators": args.rf_n_estimators,
        "top_k": args.top_k,
        "saved_models": bool(args.save_models),
        "logistic_regression_max_iter": 2000,
        "random_forest_min_samples_leaf": 1,
        "linear_svc_max_iter": 10000,
        "linear_svc_score_type": "raw decision_function",
        "linear_svc_threshold": 0.0,
        "label_shuffle_seed": args.random_seed,
        "label_shuffled_model_random_state": args.random_seed + 1,
    }
    (
        output_dir / "baseline_model_run_metadata.json"
    ).write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote metrics: {metrics_path}")
    print(f"Wrote predictions: {predictions_path}")
    print(f"Wrote invalid SMILES log: {invalid_path}")


if __name__ == "__main__":
    main()
