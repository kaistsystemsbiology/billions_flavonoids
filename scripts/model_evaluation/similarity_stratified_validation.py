from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, matthews_corrcoef, roc_auc_score,
)

DEFAULT_TARGETS = [
    "EGFR", "ESR1", "AKT1", "AR", "DPP4", "PPARA",
    "AChE", "MAOB", "COX2", "HSP90AA1", "ADRB1",
]

BINS = [0.0, 0.3, 0.5, 0.7, 1.000001]
BIN_LABELS = ["<0.30", "0.30-0.50", "0.50-0.70", ">=0.70"]


def read_targets(path: str | None) -> List[str]:
    if path is None:
        return DEFAULT_TARGETS
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        for col in ["target", "target_name", "name"]:
            if col in df.columns:
                return [str(x) for x in df[col].dropna().tolist()]
        return [str(x) for x in df.iloc[:, 0].dropna().tolist()]
    return [line.strip() for line in p.read_text().splitlines() if line.strip()]


def smiles_to_fp(smiles: str, generator):
    if not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return generator.GetFingerprint(mol)


def nearest_train_similarity(test_smiles: Iterable[str], train_df: pd.DataFrame, radius: int, n_bits: int) -> pd.DataFrame:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    train_fps, train_info = [], []
    for _, row in train_df.reset_index(drop=True).iterrows():
        fp = smiles_to_fp(row["smiles"], generator)
        if fp is None:
            continue
        train_fps.append(fp)
        train_info.append((row["smiles"], int(row["label"]), row.get("pActivity", np.nan)))
    rows = []
    for smi in test_smiles:
        fp = smiles_to_fp(smi, generator)
        if fp is None or not train_fps:
            rows.append({
                "max_tanimoto_to_train": np.nan,
                "nearest_train_smiles": "",
                "nearest_train_label": np.nan,
                "nearest_train_pActivity": np.nan,
            })
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
        idx = int(np.argmax(sims))
        nearest_smi, nearest_label, nearest_pact = train_info[idx]
        rows.append({
            "max_tanimoto_to_train": float(sims[idx]),
            "nearest_train_smiles": nearest_smi,
            "nearest_train_label": nearest_label,
            "nearest_train_pActivity": nearest_pact,
        })
    return pd.DataFrame(rows)


def assign_bin(x: float) -> str:
    if pd.isna(x):
        return "invalid"
    for lo, hi, label in zip(BINS[:-1], BINS[1:], BIN_LABELS):
        if lo <= x < hi:
            return label
    return ">=0.70" if x >= 0.7 else "invalid"


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    if len(y_true) == 0:
        return np.nan
    k = min(k, len(y_true))
    order = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true[order]))


def enrichment_factor_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    prev = float(np.mean(y_true)) if len(y_true) else np.nan
    if not np.isfinite(prev) or prev <= 0:
        return np.nan
    return precision_at_k(y_true, scores, k) / prev


def calculate_metrics(y_true: np.ndarray, scores: np.ndarray, k: int = 20, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    out = {
        "n": int(len(y_true)),
        "positives": int(np.sum(y_true == 1)),
        "negatives": int(np.sum(y_true == 0)),
    }
    prevalence = float(np.mean(y_true)) if len(y_true) else np.nan
    out["prevalence"] = prevalence
    out["pr_auc_baseline"] = prevalence
    if len(y_true) == 0:
        for key in ["auroc", "auprc", "normalized_auprc", "balanced_accuracy", "mcc", "f1", "accuracy", "precision_at_k", "enrichment_factor_at_k"]:
            out[key] = np.nan
        return out
    y_pred = (scores >= threshold).astype(int)
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    if len(np.unique(y_true)) > 1:
        out["auroc"] = float(roc_auc_score(y_true, scores))
        out["auprc"] = float(average_precision_score(y_true, scores))
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
        out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    else:
        out["auroc"] = np.nan
        out["auprc"] = np.nan
        out["balanced_accuracy"] = np.nan
        out["mcc"] = np.nan
        out["f1"] = np.nan
    if np.isfinite(out["auprc"]) and prevalence < 1:
        out["normalized_auprc"] = float((out["auprc"] - prevalence) / (1 - prevalence))
    else:
        out["normalized_auprc"] = np.nan
    out["precision_at_k"] = precision_at_k(y_true, scores, k)
    out["enrichment_factor_at_k"] = enrichment_factor_at_k(y_true, scores, k)
    return out


def load_prediction_tables(
    chemprop_path: Path | None,
    baseline_path: Path | None,
) -> pd.DataFrame:
    tables = []

    if chemprop_path is not None and chemprop_path.exists():
        chemprop = pd.read_csv(chemprop_path)
        chemprop = chemprop.rename(
            columns={"mean_score": "score"}
        )
        chemprop["model"] = "Chemprop_MPNN"
        chemprop["score_type"] = "ensemble_mean"
        chemprop["decision_threshold"] = 0.5

        tables.append(
            chemprop[
                [
                    "target",
                    "model",
                    "test_row_index",
                    "smiles",
                    "label",
                    "pActivity",
                    "score",
                    "score_type",
                    "decision_threshold",
                ]
            ]
        )

    if baseline_path is not None and baseline_path.exists():
        baseline = pd.read_csv(baseline_path).copy()

        if "score_type" not in baseline.columns:
            baseline["score_type"] = "baseline_score"

        if "decision_threshold" not in baseline.columns:
            baseline["decision_threshold"] = np.where(
                baseline["model"]
                .astype(str)
                .str.contains("LinearSVM"),
                0.0,
                0.5,
            )

        baseline["decision_threshold"] = pd.to_numeric(
            baseline["decision_threshold"],
            errors="raise",
        )

        tables.append(
            baseline[
                [
                    "target",
                    "model",
                    "test_row_index",
                    "smiles",
                    "label",
                    "pActivity",
                    "score",
                    "score_type",
                    "decision_threshold",
                ]
            ]
        )

    if not tables:
        raise FileNotFoundError(
            "No prediction tables found. "
            "Provide Chemprop and/or baseline prediction files."
        )

    return pd.concat(tables, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed/chembl_target_datasets")
    ap.add_argument("--targets-file", default="config/manuscript_targets.txt")
    ap.add_argument("--chemprop-predictions", default="results/generalisation_validation/chemprop_test_predictions_11_targets.csv")
    ap.add_argument("--baseline-predictions", default="results/baseline_models/baseline_model_test_predictions_11_targets.csv")
    ap.add_argument("--outdir", default="results/generalisation_validation")
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--n-bits", type=int, default=2048)
    ap.add_argument("--top-k", type=int, default=20)
    args = ap.parse_args()

    targets = read_targets(args.targets_file)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    pred = load_prediction_tables(Path(args.chemprop_predictions), Path(args.baseline_predictions))

    enriched_tables = []
    for target in targets:
        test_df = pd.read_csv(Path(args.data_dir) / target / "test.csv").reset_index(drop=True)
        train_df = pd.read_csv(Path(args.data_dir) / target / "train.csv")
        sim_df = nearest_train_similarity(test_df["smiles"], train_df, args.radius, args.n_bits)
        sim_df.insert(0, "test_row_index", np.arange(len(test_df)))
        sim_df.insert(0, "target", target)
        sim_df["similarity_bin"] = sim_df["max_tanimoto_to_train"].map(assign_bin)
        target_pred = pred[pred["target"] == target].merge(sim_df, on=["target", "test_row_index"], how="left")
        enriched_tables.append(target_pred)
        print(f"[similarity] {target}: {len(test_df)} test compounds")
    enriched = pd.concat(enriched_tables, ignore_index=True)
    pred_out = outdir / "similarity_stratified_test_predictions.csv"
    enriched.to_csv(pred_out, index=False)

    metric_rows = []
    for (target, model, bin_label), sub in enriched.groupby(["target", "model", "similarity_bin"], dropna=False):
        threshold_values = (
            pd.to_numeric(
                sub["decision_threshold"],
                errors="coerce",
            )
            .dropna()
            .unique()
        )

        if len(threshold_values) != 1:
            raise ValueError(
                f"Expected one decision threshold for "
                f"{target}/{model}/{bin_label}, "
                f"found {threshold_values.tolist()}."
            )

        threshold = float(threshold_values[0])

        m = calculate_metrics(
            sub["label"].values,
            sub["score"].values,
            k=args.top_k,
            threshold=threshold,
        )
        m.update({"target": target, "model": model, "similarity_bin": bin_label})
        metric_rows.append(m)
    metrics = pd.DataFrame(metric_rows)
    # Keep a stable, readable order.
    bin_order = {b: i for i, b in enumerate(BIN_LABELS + ["invalid"])}
    metrics["similarity_bin_order"] = metrics["similarity_bin"].map(bin_order).fillna(999).astype(int)
    metrics = metrics.sort_values(["target", "model", "similarity_bin_order"])
    metrics_out = outdir / "similarity_stratified_metrics.csv"
    metrics.to_csv(metrics_out, index=False)

    summary = metrics[metrics["model"] == "Chemprop_MPNN"].copy()
    summary_out = outdir / "similarity_stratified_metrics_chemprop_only.csv"
    summary.to_csv(summary_out, index=False)
    print(f"Wrote {metrics_out}")
    print(f"Wrote {pred_out}")


if __name__ == "__main__":
    main()
