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
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

DEFAULT_TARGETS = [
    "EGFR", "ESR1", "AKT1", "AR", "DPP4", "PPARA",
    "AChE", "MAOB", "COX2", "HSP90AA1", "ADRB1",
]


@dataclass
class FingerprintConfig:
    radius: int = 2
    n_bits: int = 2048


def read_targets(path: str | None) -> List[str]:
    if path is None:
        return DEFAULT_TARGETS
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Target file not found: {p}")
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        for col in ["target", "target_name", "name"]:
            if col in df.columns:
                return [str(x) for x in df[col].dropna().tolist()]
        return [str(x) for x in df.iloc[:, 0].dropna().tolist()]
    return [line.strip() for line in p.read_text().splitlines() if line.strip()]


def smiles_to_mol(smiles: str):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def fingerprint_matrix(smiles: Iterable[str], cfg: FingerprintConfig) -> Tuple[csr_matrix, List[int]]:
    """Return sparse Morgan fingerprint matrix and invalid row indices."""
    smiles = list(smiles)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=cfg.radius, fpSize=cfg.n_bits)
    row_idx: List[int] = []
    col_idx: List[int] = []
    invalid_indices: List[int] = []
    for i, smi in enumerate(smiles):
        mol = smiles_to_mol(smi)
        if mol is None:
            invalid_indices.append(i)
            continue
        fp = generator.GetFingerprint(mol)
        bits = list(fp.GetOnBits())
        row_idx.extend([i] * len(bits))
        col_idx.extend(bits)
    data = np.ones(len(row_idx), dtype=np.int8)
    X = csr_matrix((data, (row_idx, col_idx)), shape=(len(smiles), cfg.n_bits), dtype=np.int8)
    return X, invalid_indices


def safe_sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int = 20) -> float:
    if len(y_true) == 0:
        return float("nan")
    k = min(k, len(y_true))
    order = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true[order]))


def enrichment_factor_at_k(y_true: np.ndarray, scores: np.ndarray, k: int = 20) -> float:
    prevalence = float(np.mean(y_true))
    if prevalence <= 0 or math.isnan(prevalence):
        return float("nan")
    return precision_at_k(y_true, scores, k=k) / prevalence


def calculate_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5, k: int = 20) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    y_pred = (scores >= threshold).astype(int)
    prevalence = float(np.mean(y_true)) if len(y_true) else float("nan")
    out: Dict[str, float] = {
        "n": int(len(y_true)),
        "positives": int(np.sum(y_true == 1)),
        "negatives": int(np.sum(y_true == 0)),
        "prevalence": prevalence,
        "pr_auc_baseline": prevalence,
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)) if len(y_true) else float("nan"),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float("nan"),
        "precision_at_20": precision_at_k(y_true, scores, k=k),
        "enrichment_factor_at_20": enrichment_factor_at_k(y_true, scores, k=k),
    }
    if len(np.unique(y_true)) > 1:
        out["auroc"] = float(roc_auc_score(y_true, scores))
        out["auprc"] = float(average_precision_score(y_true, scores))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    if prevalence < 1 and not math.isnan(out["auprc"]):
        out["normalized_auprc"] = float((out["auprc"] - prevalence) / (1 - prevalence))
    else:
        out["normalized_auprc"] = float("nan")
    return out


def bootstrap_ci(y_true: np.ndarray, scores: np.ndarray, metric_fn, n_bootstrap: int, seed: int) -> Tuple[float, float]:
    if n_bootstrap <= 0:
        return float("nan"), float("nan")
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            vals.append(float(metric_fn(y_true[idx], scores[idx])))
        except Exception:
            continue
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def build_models(random_seed: int, rf_n_estimators: int, model_names: List[str]):
    available = {
        "Dummy_prevalence": DummyClassifier(strategy="prior", random_state=random_seed),
        "MorganFP_LogisticRegression_balanced": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            solver="liblinear",
            random_state=random_seed,
        ),
        "MorganFP_RandomForest_balanced": RandomForestClassifier(
            n_estimators=rf_n_estimators,
            max_depth=30,
            class_weight="balanced_subsample",
            random_state=random_seed,
            n_jobs=1,
        ),
        "MorganFP_LinearSVM_SGD_balanced": SGDClassifier(
            loss="hinge",
            class_weight="balanced",
            max_iter=1000,
            tol=1e-3,
            random_state=random_seed,
        ),
    }
    return {name: available[name] for name in model_names if name in available}


def score_model(model, X) -> Tuple[np.ndarray, str]:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1], "probability"
    if hasattr(model, "decision_function"):
        return safe_sigmoid(model.decision_function(X)), "decision_sigmoid"
    raise ValueError(f"Cannot obtain scores from model type {type(model)}")


def read_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    df = pd.read_csv(path)
    if "smiles" not in df.columns or "label" not in df.columns:
        raise ValueError(f"Expected columns 'smiles' and 'label' in {path}; found {df.columns.tolist()}")
    return df.copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark fingerprint-based baseline models.")
    parser.add_argument("--data-dir", default="data/processed/chembl_target_datasets")
    parser.add_argument("--targets-file", default="config/manuscript_targets.txt")
    parser.add_argument("--output-dir", default="results/baseline_models")
    parser.add_argument("--models-dir", default="models/baselines")
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--n-bits", type=int, default=2048)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--bootstrap-iterations", type=int, default=200)
    parser.add_argument("--rf-n-estimators", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--models", nargs="+", default=[
        "Dummy_prevalence",
        "MorganFP_LogisticRegression_balanced",
        "MorganFP_RandomForest_balanced",
        "MorganFP_LinearSVM_SGD_balanced",
    ], help="Baseline models to train.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    models_dir = Path(args.models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_models:
        models_dir.mkdir(parents=True, exist_ok=True)

    targets = read_targets(args.targets_file)
    fp_cfg = FingerprintConfig(radius=args.radius, n_bits=args.n_bits)
    metrics_rows: List[Dict[str, object]] = []
    prediction_rows: List[pd.DataFrame] = []
    invalid_rows: List[Dict[str, object]] = []
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    for target in targets:
        print(f"[baseline] {target}", flush=True)
        train_df = read_split(data_dir / target / "train.csv")
        test_df = read_split(data_dir / target / "test.csv")
        X_train, train_invalid = fingerprint_matrix(train_df["smiles"].astype(str), fp_cfg)
        X_test, test_invalid = fingerprint_matrix(test_df["smiles"].astype(str), fp_cfg)
        y_train = train_df["label"].astype(int).to_numpy()
        y_test = test_df["label"].astype(int).to_numpy()
        for idx in train_invalid:
            invalid_rows.append({"target": target, "split": "train", "row_index": idx, "smiles": train_df.iloc[idx]["smiles"]})
        for idx in test_invalid:
            invalid_rows.append({"target": target, "split": "test", "row_index": idx, "smiles": test_df.iloc[idx]["smiles"]})

        models = build_models(args.random_seed, args.rf_n_estimators, args.models)
        rng = np.random.default_rng(args.random_seed)
        shuffled_y_train = np.array(y_train, copy=True)
        rng.shuffle(shuffled_y_train)

        for model_name, model in models.items():
            model.fit(X_train, y_train)
            scores, score_type = score_model(model, X_test)
            metric = calculate_metrics(y_test, scores, k=args.top_k)
            auprc_low, auprc_high = bootstrap_ci(y_test, scores, average_precision_score, args.bootstrap_iterations, args.random_seed)
            auroc_low, auroc_high = bootstrap_ci(y_test, scores, roc_auc_score, args.bootstrap_iterations, args.random_seed + 1)
            metric.update({
                "target": target,
                "model": model_name,
                "score_type": score_type,
                "fingerprint_radius": args.radius,
                "fingerprint_n_bits": args.n_bits,
                "random_seed": args.random_seed,
                "auprc_ci_low": auprc_low,
                "auprc_ci_high": auprc_high,
                "auroc_ci_low": auroc_low,
                "auroc_ci_high": auroc_high,
            })
            metrics_rows.append(metric)
            pred_cols = [c for c in ["smiles", "label", "pActivity"] if c in test_df.columns]
            pred = test_df[pred_cols].copy()
            pred.insert(0, "target", target)
            pred.insert(1, "model", model_name)
            pred.insert(2, "test_row_index", np.arange(len(test_df)))
            pred["score"] = scores
            pred["predicted_label_at_0.5"] = (scores >= 0.5).astype(int)
            prediction_rows.append(pred)
            if args.save_models:
                mdir = models_dir / target
                mdir.mkdir(parents=True, exist_ok=True)
                joblib.dump({
                    "model": model,
                    "model_name": model_name,
                    "target": target,
                    "fingerprint_config": asdict(fp_cfg),
                    "train_path": str(data_dir / target / "train.csv"),
                    "test_path": str(data_dir / target / "test.csv"),
                    "label_source": "label",
                }, mdir / f"{model_name}.joblib")

        # Label-shuffled negative control.
        shuffled_model_name = "LabelShuffled_LogisticRegression"
        shuffled_model = LogisticRegression(max_iter=3000, class_weight="balanced", solver="liblinear", random_state=args.random_seed)
        shuffled_model.fit(X_train, shuffled_y_train)
        scores, score_type = score_model(shuffled_model, X_test)
        metric = calculate_metrics(y_test, scores, k=args.top_k)
        auprc_low, auprc_high = bootstrap_ci(y_test, scores, average_precision_score, args.bootstrap_iterations, args.random_seed)
        auroc_low, auroc_high = bootstrap_ci(y_test, scores, roc_auc_score, args.bootstrap_iterations, args.random_seed + 1)
        metric.update({
            "target": target,
            "model": shuffled_model_name,
            "score_type": score_type,
            "fingerprint_radius": args.radius,
            "fingerprint_n_bits": args.n_bits,
            "random_seed": args.random_seed,
            "auprc_ci_low": auprc_low,
            "auprc_ci_high": auprc_high,
            "auroc_ci_low": auroc_low,
            "auroc_ci_high": auroc_high,
        })
        metrics_rows.append(metric)
        pred_cols = [c for c in ["smiles", "label", "pActivity"] if c in test_df.columns]
        pred = test_df[pred_cols].copy()
        pred.insert(0, "target", target)
        pred.insert(1, "model", shuffled_model_name)
        pred.insert(2, "test_row_index", np.arange(len(test_df)))
        pred["score"] = scores
        pred["predicted_label_at_0.5"] = (scores >= 0.5).astype(int)
        prediction_rows.append(pred)
        if args.save_models:
            mdir = models_dir / target
            mdir.mkdir(parents=True, exist_ok=True)
            joblib.dump({
                "model": shuffled_model,
                "model_name": shuffled_model_name,
                "target": target,
                "fingerprint_config": asdict(fp_cfg),
                "train_path": str(data_dir / target / "train.csv"),
                "test_path": str(data_dir / target / "test.csv"),
                "label_source": "shuffled-label negative control",
            }, mdir / f"{shuffled_model_name}.joblib")
        del train_df, test_df, X_train, X_test, y_train, y_test, models, shuffled_model
        gc.collect()

    metrics_path = output_dir / "baseline_model_metrics_11_targets.csv"
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)
    predictions_path = output_dir / "baseline_model_test_predictions_11_targets.csv"
    pd.concat(prediction_rows, ignore_index=True).to_csv(predictions_path, index=False)
    invalid_path = output_dir / "baseline_model_invalid_smiles_log.csv"
    pd.DataFrame(invalid_rows, columns=["target", "split", "row_index", "smiles"]).to_csv(invalid_path, index=False)
    metadata = {
        "targets": targets,
        "fingerprint_config": asdict(fp_cfg),
        "models": args.models + ["LabelShuffled_LogisticRegression"],
        "random_seed": args.random_seed,
        "bootstrap_iterations": args.bootstrap_iterations,
        "rf_n_estimators": args.rf_n_estimators,
        "top_k": args.top_k,
        "saved_models": bool(args.save_models),
    }
    (output_dir / "baseline_model_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote metrics: {metrics_path}")
    print(f"Wrote predictions: {predictions_path}")
    print(f"Wrote invalid SMILES log: {invalid_path}")


if __name__ == "__main__":
    main()
