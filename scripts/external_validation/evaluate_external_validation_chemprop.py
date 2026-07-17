from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

DEFAULT_TARGETS = ["AR", "EGFR", "COX2", "MAOB", "AChE"]


def read_targets(path: str | None) -> List[str]:
    if path is None:
        return DEFAULT_TARGETS
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        col = "target" if "target" in df.columns else df.columns[0]
        return [str(x) for x in df[col].dropna().tolist()]
    return [line.strip() for line in p.read_text().splitlines() if line.strip()]


def precision_at_k(y_true, scores, k):
    if len(y_true) == 0:
        return np.nan
    k = min(k, len(y_true))
    idx = np.argsort(scores)[::-1][:k]
    return float(np.mean(np.asarray(y_true)[idx]))


def calc_metrics(y_true, scores, k=20, threshold=0.5):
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
    ap.add_argument("--chemprop-models-dir", default="models/chemprop")
    ap.add_argument("--outdir", default="results/external_validation")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--top-k", type=int, default=20)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    targets = read_targets(args.targets_file)
    path = Path(args.external_prepared)
    if not path.exists() or path.stat().st_size == 0:
        pd.DataFrame([{"status": "no_prepared_external_dataset", "metrics_rows": 0}]).to_csv(outdir / "external_validation_chemprop_status.csv", index=False)
        pd.DataFrame().to_csv(outdir / "external_validation_chemprop_metrics.csv", index=False)
        print("No prepared external dataset found for Chemprop evaluation.")
        return
    df = pd.read_csv(path)
    if df.empty:
        pd.DataFrame([{"status": "prepared_external_dataset_empty", "metrics_rows": 0}]).to_csv(outdir / "external_validation_chemprop_status.csv", index=False)
        pd.DataFrame().to_csv(outdir / "external_validation_chemprop_metrics.csv", index=False)
        print("Prepared external dataset is empty for Chemprop evaluation.")
        return

    metric_rows, pred_rows, status_rows = [], [], []
    temp_dir = outdir / "chemprop_temp"; temp_dir.mkdir(exist_ok=True)
    for target in targets:
        sub = df[df["target"] == target].copy()
        if sub.empty:
            status_rows.append({"target": target, "status": "no_records", "n": 0})
            continue
        if sub["label"].nunique() < 2:
            status_rows.append({"target": target, "status": "insufficient_classes", "n": len(sub), "positives": int((sub['label']==1).sum()), "negatives": int((sub['label']==0).sum())})
            continue
        test_path = temp_dir / f"{target}_external_for_chemprop.csv"
        pd.DataFrame({"smiles": sub["canonical_smiles"].tolist()}).to_csv(test_path, index=False)
        seed_cols = []
        for seed in range(3):
            ckpt = Path(args.chemprop_models_dir) / target / "fold_0" / f"model_{seed}" / "model.pt"
            if not ckpt.exists():
                status_rows.append({"target": target, "status": f"missing_checkpoint_seed{seed}", "n": len(sub)})
                continue
            pred_out = temp_dir / f"{target}_seed{seed}_external_predictions.csv"
            cmd = ["chemprop_predict", "--test_path", str(test_path), "--checkpoint_path", str(ckpt), "--preds_path", str(pred_out)]
            if args.device == "cpu":
                cmd += ["--no_cuda"]
            subprocess.run(cmd, check=True)
            pred = pd.read_csv(pred_out)
            score_col = [c for c in pred.columns if c != "smiles"][-1]
            sub[f"seed{seed}_score"] = pred[score_col].values
            seed_cols.append(f"seed{seed}_score")
        if len(seed_cols) < 1:
            continue
        sub["chemprop_mean_score"] = sub[seed_cols].mean(axis=1)
        sub["chemprop_sd_score"] = sub[seed_cols].std(axis=1)
        y = sub["label"].values.astype(int)
        m = calc_metrics(y, sub["chemprop_mean_score"].values, k=args.top_k)
        m.update({"target": target, "model": "Chemprop_MPNN_ensemble", "external_source": ";".join(sorted(map(str, sub.get("source", pd.Series(["external"])).dropna().unique()))), "n_seed_models": len(seed_cols)})
        metric_rows.append(m)
        keep = [c for c in ["source", "target", "canonical_smiles", "pActivity", "label", "compound_id", "assay_id", "reference_id", "exact_train_overlap"] if c in sub.columns]
        tmp = sub[keep + seed_cols + ["chemprop_mean_score", "chemprop_sd_score"]].copy()
        pred_rows.append(tmp)
        status_rows.append({"target": target, "status": "ok", "n": len(sub), "positives": int((y==1).sum()), "negatives": int((y==0).sum()), "n_seed_models": len(seed_cols)})
    pd.DataFrame(status_rows).to_csv(outdir / "external_validation_chemprop_status.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(outdir / "external_validation_chemprop_metrics.csv", index=False)
    preds = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    preds.to_csv(outdir / "external_validation_chemprop_predictions.csv", index=False)
    print(f"Wrote {outdir / 'external_validation_chemprop_metrics.csv'} ({len(metric_rows)} rows)")


if __name__ == "__main__":
    main()
