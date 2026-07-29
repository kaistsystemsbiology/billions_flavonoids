from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Scaffolds
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, matthews_corrcoef, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

DEFAULT_TARGETS = [
    "EGFR", "ESR1", "AKT1", "AR", "DPP4", "PPARA",
    "AChE", "MAOB", "COX2", "HSP90AA1", "ADRB1",
]

FLAVONOID_CORE_SMARTS = {
    "flavone_or_flavonol": "O=c1cc(-c2ccccc2)oc2ccccc12",
    "flavanone": "O=C1CC(c2ccccc2)Oc2ccccc21",
    "isoflavone": "O=c1c(-c2ccccc2)coc2ccccc12",
    "chalcone": "O=C(/C=C/c1ccccc1)c1ccccc1",
    "dihydroflavonol": "O=C1C(O)C(c2ccccc2)Oc2ccccc21",
}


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


def smiles_to_mol(smiles: str):
    if not isinstance(smiles, str):
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def fingerprint_matrix(smiles: Iterable[str], generator, n_bits: int):
    arrays, invalid = [], []
    for i, smi in enumerate(smiles):
        mol = smiles_to_mol(smi)
        if mol is None:
            invalid.append(i)
            arrays.append(np.zeros(n_bits, dtype=np.int8))
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)
        arr = np.zeros(n_bits, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        arrays.append(arr)
    return np.vstack(arrays), invalid


def score_model(model, X):
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float), 0.5
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float), 0.0
    raise ValueError(f"Cannot score model type {type(model)}")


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
    out = {"n": int(len(y_true)), "positives": int(np.sum(y_true == 1)), "negatives": int(np.sum(y_true == 0))}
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
        out["auroc"] = out["auprc"] = out["balanced_accuracy"] = out["mcc"] = out["f1"] = np.nan
    out["normalized_auprc"] = float((out["auprc"] - prevalence) / (1 - prevalence)) if np.isfinite(out["auprc"]) and prevalence < 1 else np.nan
    out["precision_at_k"] = precision_at_k(y_true, scores, k)
    out["enrichment_factor_at_k"] = enrichment_factor_at_k(y_true, scores, k)
    return out


def build_flavonoid_reference(flavonoid_file: Path, radius: int, n_bits: int):
    flav = pd.read_csv(flavonoid_file)
    fps, names, smiles = [], [], []
    for _, row in flav.iterrows():
        mol = smiles_to_mol(row["canonical_smiles"])
        if mol is None:
            continue
        fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
        names.append(row.get("compound_name", row.get("compound_id", "")))
        smiles.append(row["canonical_smiles"])
    return fps, names, smiles


def flavonoid_like_annotations(df: pd.DataFrame, flav_fps, flav_names, flav_smiles, radius: int, n_bits: int, threshold: float) -> pd.DataFrame:
    patterns = {name: Chem.MolFromSmarts(smarts) for name, smarts in FLAVONOID_CORE_SMARTS.items()}
    rows = []
    for smi in df["smiles"]:
        mol = smiles_to_mol(smi)
        if mol is None:
            rows.append({
                "flavonoid_like_by_smarts": False,
                "flavonoid_core_match": "",
                "max_similarity_to_1146": np.nan,
                "nearest_1146_name": "",
                "nearest_1146_smiles": "",
            })
            continue
        smarts_hits = [name for name, patt in patterns.items() if patt is not None and mol.HasSubstructMatch(patt)]
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        sims = DataStructs.BulkTanimotoSimilarity(fp, flav_fps)
        if sims:
            idx = int(np.argmax(sims))
            max_sim = float(sims[idx])
            nearest_name = flav_names[idx]
            nearest_smiles = flav_smiles[idx]
        else:
            max_sim = np.nan; nearest_name = ""; nearest_smiles = ""
        rows.append({
            "flavonoid_like_by_smarts": bool(smarts_hits),
            "flavonoid_core_match": ";".join(smarts_hits),
            "max_similarity_to_1146": max_sim,
            "nearest_1146_name": nearest_name,
            "nearest_1146_smiles": nearest_smiles,
        })
    ann = pd.DataFrame(rows)
    ann["flavonoid_like_by_similarity"] = ann["max_similarity_to_1146"] >= threshold
    ann["is_flavonoid_like"] = ann["flavonoid_like_by_smarts"] | ann["flavonoid_like_by_similarity"]
    return ann


def murcko_scaffold(smiles: str) -> str:
    mol = smiles_to_mol(smiles)
    if mol is None:
        return "invalid"
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "no_scaffold"
    except Exception:
        return "invalid"


def scaffold_train_val_split(df: pd.DataFrame, val_size: float, seed: int):
    if len(df) < 10 or df["label"].nunique() < 2:
        return df.copy(), df.iloc[0:0].copy()
    groups = df["smiles"].map(murcko_scaffold).values
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, df["label"], groups=groups))
    return df.iloc[train_idx].copy(), df.iloc[val_idx].copy()


def build_models(seed: int, rf_n_estimators: int):
    return {
        "Dummy_prevalence": DummyClassifier(strategy="prior"),
        "MorganFP_LogisticRegression_balanced": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=seed,
        ),
        "MorganFP_RandomForest_balanced": RandomForestClassifier(
            n_estimators=rf_n_estimators,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
            min_samples_leaf=1,
        ),
        "MorganFP_LinearSVM_balanced": LinearSVC(
            class_weight="balanced",
            random_state=seed,
            max_iter=10000,
            dual=True,
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed/chembl_target_datasets")
    ap.add_argument("--flavonoids", default="data/inference/flavonoid_library_1146_smiles.csv")
    ap.add_argument("--targets-file", default="config/manuscript_targets.txt")
    ap.add_argument("--outdir", default="results/generalisation_validation")
    ap.add_argument("--models-dir", default="models/flavonoid_like_holdout_baselines")
    ap.add_argument("--similarity-threshold", type=float, default=0.50)
    ap.add_argument("--min-class-count", type=int, default=5)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--n-bits", type=int, default=2048)
    ap.add_argument("--val-size", type=float, default=0.10)
    ap.add_argument("--random-seed", type=int, default=0)
    ap.add_argument("--rf-n-estimators", type=int, default=80)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--save-models", action="store_true")
    args = ap.parse_args()

    targets = read_targets(args.targets_file)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(args.models_dir); models_dir.mkdir(parents=True, exist_ok=True)
    generator = None
    flav_fps, flav_names, flav_smiles = build_flavonoid_reference(Path(args.flavonoids), args.radius, args.n_bits)

    annotation_tables, metrics_rows, prediction_rows, summary_rows = [], [], [], []
    for target in targets:
        print(f"[flavonoid-holdout] {target}")
        all_df = pd.read_csv(Path(args.data_dir) / target / "all_data.csv").reset_index(drop=True)
        ann = flavonoid_like_annotations(all_df, flav_fps, flav_names, flav_smiles, args.radius, args.n_bits, args.similarity_threshold)
        annotated = pd.concat([all_df, ann], axis=1)
        annotated.insert(0, "row_index", np.arange(len(annotated)))
        annotated.insert(0, "target", target)
        annotation_tables.append(annotated)

        holdout = annotated[annotated["is_flavonoid_like"]].copy().reset_index(drop=True)
        pool = annotated[~annotated["is_flavonoid_like"]].copy().reset_index(drop=True)
        holdout_pos = int((holdout["label"] == 1).sum())
        holdout_neg = int((holdout["label"] == 0).sum())
        status = "ok" if holdout_pos >= args.min_class_count and holdout_neg >= args.min_class_count and len(pool) > 20 and pool["label"].nunique() == 2 else "insufficient_holdout_or_training_classes"
        summary_rows.append({
            "target": target,
            "all_n": len(annotated),
            "holdout_n": len(holdout),
            "holdout_pos": holdout_pos,
            "holdout_neg": holdout_neg,
            "holdout_prevalence": holdout_pos / len(holdout) if len(holdout) else np.nan,
            "train_pool_n": len(pool),
            "train_pool_pos": int((pool["label"] == 1).sum()),
            "train_pool_neg": int((pool["label"] == 0).sum()),
            "status": status,
        })
        if status != "ok":
            continue

        train_df, val_df = scaffold_train_val_split(pool, args.val_size, args.random_seed)
        X_train, _ = fingerprint_matrix(train_df["smiles"], generator, args.n_bits)
        X_holdout, _ = fingerprint_matrix(holdout["smiles"], generator, args.n_bits)
        y_train = train_df["label"].astype(int).values
        y_holdout = holdout["label"].astype(int).values
        model_defs = build_models(args.random_seed, args.rf_n_estimators)
        target_model_dir = models_dir / target; target_model_dir.mkdir(parents=True, exist_ok=True)

        # Standard models.
        for model_name, model in model_defs.items():
            model.fit(X_train, y_train)
            scores, threshold = score_model(model, X_holdout)
            m = calculate_metrics(y_holdout, scores, k=args.top_k, threshold=threshold)
            m.update({
                "target": target,
                "model": model_name,
                "flavonoid_like_definition": "SMARTS_OR_similarity_to_1146",
                "similarity_threshold": args.similarity_threshold,
                "train_n": len(train_df),
                "train_pos": int((train_df["label"] == 1).sum()),
                "train_neg": int((train_df["label"] == 0).sum()),
                "val_n": len(val_df),
                "holdout_n": len(holdout),
                "holdout_pos": holdout_pos,
                "holdout_neg": holdout_neg,
            })
            metrics_rows.append(m)
            pred_df = holdout[["target", "smiles", "label", "pActivity", "max_similarity_to_1146", "flavonoid_core_match", "nearest_1146_name", "nearest_1146_smiles"]].copy()
            pred_df["model"] = model_name
            pred_df["score"] = scores
            prediction_rows.append(pred_df)
            if args.save_models:
                joblib.dump(model, target_model_dir / f"{model_name}.joblib")

        # Label-shuffled logistic-regression negative control.
        rng = np.random.default_rng(args.random_seed)
        shuffled_y = y_train.copy(); rng.shuffle(shuffled_y)
        shuffled_model = LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", random_state=args.random_seed + 1)
        shuffled_model.fit(X_train, shuffled_y)
        scores, threshold = score_model(shuffled_model, X_holdout)
        m = calculate_metrics(y_holdout, scores, k=args.top_k, threshold=threshold)
        m.update({
            "target": target,
            "model": "LabelShuffled_LogisticRegression",
            "flavonoid_like_definition": "SMARTS_OR_similarity_to_1146",
            "similarity_threshold": args.similarity_threshold,
            "train_n": len(train_df),
            "train_pos": int((train_df["label"] == 1).sum()),
            "train_neg": int((train_df["label"] == 0).sum()),
            "val_n": len(val_df),
            "holdout_n": len(holdout),
            "holdout_pos": holdout_pos,
            "holdout_neg": holdout_neg,
        })
        metrics_rows.append(m)
        pred_df = holdout[["target", "smiles", "label", "pActivity", "max_similarity_to_1146", "flavonoid_core_match", "nearest_1146_name", "nearest_1146_smiles"]].copy()
        pred_df["model"] = "LabelShuffled_LogisticRegression"
        pred_df["score"] = scores
        prediction_rows.append(pred_df)
        if args.save_models:
            joblib.dump(shuffled_model, target_model_dir / "LabelShuffled_LogisticRegression.joblib")

    annotation_out = outdir / "flavonoid_like_compound_annotations.csv"
    pd.concat(annotation_tables, ignore_index=True).to_csv(annotation_out, index=False)

    annotation_bytes = annotation_out.read_bytes()
    cleaned_annotation_lines = []
    for physical_line in annotation_bytes.splitlines(keepends=True):
        if physical_line.endswith(b'\r\n'):
            body, ending = physical_line[:-2], b'\r\n'
        elif physical_line.endswith(b'\n'):
            body, ending = physical_line[:-1], b'\n'
        elif physical_line.endswith(b'\r'):
            body, ending = physical_line[:-1], b'\r'
        else:
            body, ending = physical_line, b''
        cleaned_annotation_lines.append(body.rstrip(b' \t') + ending)
    annotation_out.write_bytes(b''.join(cleaned_annotation_lines))
    summary_out = outdir / "flavonoid_like_holdout_dataset_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_out, index=False)
    metrics_out = outdir / "flavonoid_like_holdout_metrics.csv"
    pd.DataFrame(metrics_rows).to_csv(metrics_out, index=False)
    predictions_out = outdir / "flavonoid_like_holdout_predictions.csv"
    if prediction_rows:
        pd.concat(prediction_rows, ignore_index=True).to_csv(predictions_out, index=False)
    else:
        pd.DataFrame().to_csv(predictions_out, index=False)
    metadata = {
        "definition": "flavonoid-like if broad flavonoid-core SMARTS match OR max Morgan Tanimoto similarity to the 1,146-flavonoid library is above threshold",
        "similarity_threshold": args.similarity_threshold,
        "min_class_count": args.min_class_count,
        "fingerprint_radius": args.radius,
        "fingerprint_n_bits": args.n_bits,
        "random_seed": args.random_seed,
        "rf_n_estimators": args.rf_n_estimators,
    }
    (outdir / "flavonoid_like_holdout_run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Wrote {summary_out}")
    print(f"Wrote {metrics_out}")
    print(f"Wrote {annotation_out}")


if __name__ == "__main__":
    main()
