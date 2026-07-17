from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError


def safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except EmptyDataError:
        return pd.DataFrame()


def read_metrics(path: Path, metric_file: str, overlap_mode: str) -> pd.DataFrame:
    df = safe_read_csv(path / metric_file)
    if df.empty:
        return pd.DataFrame()
    df["overlap_removal"] = overlap_mode
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", default="results/external_validation/train_overlap_removed")
    ap.add_argument("--all-dir", default="results/external_validation/all_chembl_overlap_removed")
    ap.add_argument("--outdir", default="results/external_validation/overlap_sensitivity")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    train_dir = Path(args.train_dir)
    all_dir = Path(args.all_dir)

    # Preparation status comparison.
    prep_tables = []
    for mode, d in [("training_set_exact_overlap_removed", train_dir), ("all_chembl_exact_overlap_removed", all_dir)]:
        x = safe_read_csv(d / "external_validation_preparation_status.csv")
        if not x.empty:
            x["overlap_removal"] = mode
            prep_tables.append(x)
    prep = pd.concat(prep_tables, ignore_index=True) if prep_tables else pd.DataFrame()
    prep.to_csv(outdir / "external_overlap_sensitivity_preparation_status.csv", index=False)

    # Metrics comparison for baseline models and Chemprop.
    baseline_parts = [
        read_metrics(train_dir, "external_validation_metrics.csv", "training_set_exact_overlap_removed"),
        read_metrics(all_dir, "external_validation_metrics.csv", "all_chembl_exact_overlap_removed"),
    ]
    chemprop_parts = [
        read_metrics(train_dir, "external_validation_chemprop_metrics.csv", "training_set_exact_overlap_removed"),
        read_metrics(all_dir, "external_validation_chemprop_metrics.csv", "all_chembl_exact_overlap_removed"),
    ]
    baseline = pd.concat([x for x in baseline_parts if not x.empty], ignore_index=True) if any(not x.empty for x in baseline_parts) else pd.DataFrame()
    chemprop = pd.concat([x for x in chemprop_parts if not x.empty], ignore_index=True) if any(not x.empty for x in chemprop_parts) else pd.DataFrame()
    baseline.to_csv(outdir / "external_overlap_sensitivity_baseline_metrics.csv", index=False)
    chemprop.to_csv(outdir / "external_overlap_sensitivity_chemprop_metrics.csv", index=False)

    # Compact delta table for Chemprop.
    if not chemprop.empty and {"target", "normalized_auprc", "auroc", "mcc", "n"}.issubset(chemprop.columns):
        pivot = chemprop.pivot_table(
            index=["target", "model"],
            columns="overlap_removal",
            values=["n", "positives", "negatives", "auroc", "auprc", "normalized_auprc", "mcc"],
            aggfunc="first",
        )
        pivot.columns = [f"{metric}__{mode}" for metric, mode in pivot.columns]
        pivot = pivot.reset_index()
        if "normalized_auprc__all_chembl_exact_overlap_removed" in pivot and "normalized_auprc__training_set_exact_overlap_removed" in pivot:
            pivot["delta_normalized_auprc_all_minus_train"] = pivot["normalized_auprc__all_chembl_exact_overlap_removed"] - pivot["normalized_auprc__training_set_exact_overlap_removed"]
        if "n__all_chembl_exact_overlap_removed" in pivot and "n__training_set_exact_overlap_removed" in pivot:
            pivot["delta_n_all_minus_train"] = pivot["n__all_chembl_exact_overlap_removed"] - pivot["n__training_set_exact_overlap_removed"]
        pivot.to_csv(outdir / "external_overlap_sensitivity_chemprop_delta.csv", index=False)
    else:
        pd.DataFrame().to_csv(outdir / "external_overlap_sensitivity_chemprop_delta.csv", index=False)

    # Markdown summary.
    lines = ["# External exact-overlap sensitivity summary", ""]
    lines.append("This analysis compares the primary external validation, which removes exact canonical-SMILES overlap with the ChEMBL training set, with a stricter sensitivity analysis that removes exact overlap with all ChEMBL-derived records for the corresponding target (train, validation and test/all_data).")
    lines.append("")
    if not prep.empty:
        cols = [c for c in ["target", "overlap_removal", "status", "input_records", "prepared_records", "positives", "negatives", "exact_overlap_removed", "exact_train_overlap_removed"] if c in prep.columns]
        lines.append("## Preparation status")
        lines.append(prep[cols].to_markdown(index=False))
        lines.append("")
    else:
        lines.append("No external-validation preparation records were available. Provide BindingDB/PubChem curated records or rerun with RUN_BINDINGDB_FETCH=1.")
        lines.append("")
    if not chemprop.empty:
        cols = [c for c in ["target", "model", "overlap_removal", "n", "positives", "negatives", "prevalence", "auroc", "auprc", "normalized_auprc", "mcc"] if c in chemprop.columns]
        lines.append("## Chemprop external-validation metrics")
        lines.append(chemprop[cols].to_markdown(index=False))
        lines.append("")
    else:
        lines.append("No Chemprop external-validation metrics were available.")
        lines.append("")
    (outdir / "EXTERNAL_OVERLAP_SENSITIVITY_SUMMARY.md").write_text("\n".join(lines))
    print(f"Wrote {outdir}")


if __name__ == "__main__":
    main()
