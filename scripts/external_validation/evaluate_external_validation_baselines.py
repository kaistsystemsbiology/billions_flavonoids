from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

DEFAULT_TARGETS = ["AR", "EGFR", "COX2", "MAOB", "AChE"]
BASELINE_MODEL_FILES = {
    "Dummy_prevalence": "Dummy_prevalence.joblib",
    "MorganFP_LogisticRegression_balanced": "MorganFP_LogisticRegression_balanced.joblib",
    "MorganFP_RandomForest_balanced": "MorganFP_RandomForest_balanced.joblib",
    "MorganFP_LinearSVM_SGD_balanced": "MorganFP_LinearSVM_SGD_balanced.joblib",
    "LabelShuffled_LogisticRegression": "LabelShuffled_LogisticRegression.joblib",
}


def read_targets(path: str | None) -> List[str]:
    if path is None:
        return DEFAULT_TARGETS
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        col = "target" if "target" in df.columns else df.columns[0]
        return [str(x) for x in df[col].dropna().tolist()]
    return [line.strip() for line in p.read_text().splitlines() if line.strip()]


def smiles_to_mol(smiles):
    if not isinstance(smiles, str):
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def fingerprint_matrix(smiles: Iterable[str], radius: int, n_bits: int):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    rows, cols, invalid = [], [], []
    smiles = list(smiles)
    for i, smi in enumerate(smiles):
        mol = smiles_to_mol(smi)
        if mol is None:
            invalid.append(i)
            continue
        fp = gen.GetFingerprint(mol)
        bits = list(fp.GetOnBits())
        rows.extend([i] * len(bits)); cols.extend(bits)
    X = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(smiles), n_bits), dtype=np.int8)
    return X, invalid


def unwrap_model(obj):
    """Return the sklearn estimator from a saved model object.

    Baseline models in this repository are saved as small dictionaries that
    contain the estimator plus metadata (model name, target, fingerprint
    settings and file provenance).  Older versions of this script expected a
    bare sklearn estimator and therefore failed with "Cannot score model
    <class 'dict'>".  This helper keeps the public joblib files
    self-documenting while making external validation robust.
    """
    if isinstance(obj, dict):
        for key in ("model", "estimator", "classifier", "sklearn_model"):
            candidate = obj.get(key)
            if candidate is not None and (
                hasattr(candidate, "predict_proba")
                or hasattr(candidate, "decision_function")
                or hasattr(candidate, "predict")
            ):
                return candidate
    return obj


def score_model(model, X):
    model = unwrap_model(model)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = getattr(model, "classes_", None)
        if classes is not None and 1 in list(classes):
            class_index = list(classes).index(1)
        else:
            class_index = 1 if proba.shape[1] > 1 else 0
        return np.asarray(proba[:, class_index], dtype=float)
    if hasattr(model, "decision_function"):
        z = np.asarray(model.decision_function(X), dtype=float)
        z = np.clip(z, -50, 50)
        return 1.0 / (1.0 + np.exp(-z))
    if hasattr(model, "predict"):
        return np.asarray(model.predict(X), dtype=float)
    raise ValueError(f"Cannot score model object of type {type(model)} after unwrapping")


def precision_at_k(y_true, scores, k):
    if len(y_true) == 0:
        return np.nan
    k = min(k, len(y_true))
    idx = np.argsort(scores)[::-1][:k]
    return float(np.mean(np.asarray(y_true)[idx]))


def metrics(y_true, scores, k=20, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    out = {"n": len(y_true), "positives": int((y_true == 1).sum()), "negatives": int((y_true == 0).sum())}
    prev = float(np.mean(y_true)) if len(y_true) else np.nan
    out["prevalence"] = prev
    out["pr_auc_baseline"] = prev
    y_pred = (scores >= threshold).astype(int) if len(y_true) else np.array([])
    if len(y_true) and len(np.unique(y_true)) > 1:
        out["auroc"] = float(roc_auc_score(y_true, scores))
        out["auprc"] = float(average_precision_score(y_true, scores))
        out["normalized_auprc"] = float((out["auprc"] - prev) / (1 - prev)) if prev < 1 else np.nan
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
        out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    else:
        out.update({"auroc": np.nan, "auprc": np.nan, "normalized_auprc": np.nan, "balanced_accuracy": np.nan, "mcc": np.nan, "f1": np.nan})
    out["precision_at_k"] = precision_at_k(y_true, scores, k)
    out["enrichment_factor_at_k"] = out["precision_at_k"] / prev if np.isfinite(prev) and prev > 0 else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--external-prepared", default="results/external_validation/external_validation_dataset_prepared.csv")
    ap.add_argument("--targets-file", default="config/selected_target_uniprots.csv")
    ap.add_argument("--baseline-models-dir", default="models/baselines")
    ap.add_argument("--outdir", default="results/external_validation")
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--n-bits", type=int, default=2048)
    ap.add_argument("--top-k", type=int, default=20)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    targets = read_targets(args.targets_file)
    path = Path(args.external_prepared)
    if not path.exists() or path.stat().st_size == 0:
        pd.DataFrame([{"status": "no_prepared_external_dataset", "metrics_rows": 0}]).to_csv(outdir / "external_validation_benchmark_status.csv", index=False)
        pd.DataFrame().to_csv(outdir / "external_validation_metrics.csv", index=False)
        print("No prepared external dataset found.")
        return
    df = pd.read_csv(path)
    if df.empty:
        pd.DataFrame([{"status": "prepared_external_dataset_empty", "metrics_rows": 0}]).to_csv(outdir / "external_validation_benchmark_status.csv", index=False)
        pd.DataFrame().to_csv(outdir / "external_validation_metrics.csv", index=False)
        print("Prepared external dataset is empty.")
        return

    pred_rows, metric_rows, status_rows = [], [], []
    for target in targets:
        sub = df[df["target"] == target].copy()
        if sub.empty:
            status_rows.append({"target": target, "status": "no_records", "n": 0})
            continue
        if sub["label"].nunique() < 2:
            status_rows.append({"target": target, "status": "insufficient_classes", "n": len(sub)})
            continue
        X, invalid = fingerprint_matrix(sub["canonical_smiles"].tolist(), args.radius, args.n_bits)
        y = sub["label"].values.astype(int)
        status_rows.append({"target": target, "status": "ok", "n": len(sub), "positives": int((y==1).sum()), "negatives": int((y==0).sum()), "invalid_smiles": len(invalid)})
        for model_name, fn in BASELINE_MODEL_FILES.items():
            mpath = Path(args.baseline_models_dir) / target / fn
            if not mpath.exists():
                continue
            model = joblib.load(mpath)
            scores = score_model(model, X)
            m = metrics(y, scores, k=args.top_k)
            m.update({"target": target, "model": model_name, "external_source": ";".join(sorted(map(str, sub.get("source", pd.Series(["external"])).dropna().unique())))})
            metric_rows.append(m)
            tmp = sub[["source", "target", "canonical_smiles", "pActivity", "label"]].copy()
            tmp["model"] = model_name; tmp["score"] = scores
            pred_rows.append(tmp)
    pd.DataFrame(status_rows).to_csv(outdir / "external_validation_benchmark_status.csv", index=False)
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(outdir / "external_validation_metrics.csv", index=False)
    preds_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    preds_df.to_csv(outdir / "external_validation_predictions.csv", index=False)
    print(f"Wrote {outdir / 'external_validation_metrics.csv'} ({len(metrics_df)} rows)")

if __name__ == "__main__":
    main()
