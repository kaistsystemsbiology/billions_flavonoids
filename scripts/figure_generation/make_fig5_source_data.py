from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

TARGET_ORDER = ["DPP4", "AR", "AKT1", "EGFR", "HSP90AA1", "ESR1", "PPARA", "COX2", "ADRB1", "AChE", "MAOB"]
EXTERNAL_TARGET_ORDER = ["MAOB", "AChE", "AR", "EGFR", "COX2"]
SIM_BIN_ORDER = ["<0.30", "0.30-0.50", "0.50-0.70", ">=0.70"]
MODEL_MAP = {
    "Chemprop_MPNN": "Chemprop_MPNN",
    "MorganFP_RandomForest_balanced": "RF",
    "MorganFP_LogisticRegression_balanced": "LR",
    "MorganFP_LinearSVM_SGD_balanced": "SVM",
    "Dummy_prevalence": "Dummy_prevalence",
    "LabelShuffled_LogisticRegression": "LabelShuffled_LogisticRegression",
}
SUPPORT_TIER = {"MAOB": 1, "AChE": 1, "AR": 2, "EGFR": 2, "COX2": 3}
BIOCHEM_SELECTED = {"MAOB": True, "AChE": True, "AR": False, "EGFR": False, "COX2": False}
EXPERIMENTALLY_TESTED = BIOCHEM_SELECTED.copy()
BOUNDARY_CASE = {"MAOB": False, "AChE": False, "AR": False, "EGFR": False, "COX2": True}


def similarity_bin(value: float) -> str:
    if value < 0.30:
        return "<0.30"
    if value < 0.50:
        return "0.30-0.50"
    if value < 0.70:
        return "0.50-0.70"
    return ">=0.70"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="results/figure_source_data")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Remove old Fig. 5 source-data CSVs so the directory mirrors the revised panel layout.
    for p in outdir.glob("fig5*.csv"):
        p.unlink()
    for p in outdir.glob("validation_design_matched_lower_ranked_analogues.csv"):
        p.unlink()

    # Fig. 5a workflow counts
    pred = pd.read_csv("results/model_predictions/flavonoid_library_1146_seedwise_predictions.csv")
    pri = pd.read_csv("results/prioritisation/flavonoid_library_1146_prioritisation_table.csv")
    bench = pd.read_csv("results/baseline_models/baseline_model_metrics_11_targets.csv")
    fig5a = pd.DataFrame([
        {"metric": "targets", "value": 11},
        {"metric": "flavonoids", "value": len(pred)},
        {"metric": "compound_target_scores", "value": len(pri)},
        {"metric": "chemprop_seed_models_per_target", "value": 3},
        {"metric": "external_validation_targets", "value": 5},
        {"metric": "initial_model_nominations", "value": 5},
        {"metric": "biochemical_validation_targets", "value": 2},
        {"metric": "baseline_control_model_target_combinations", "value": len(bench)},
    ])
    fig5a.to_csv(outdir / "fig5a_workflow_counts.csv", index=False)

    # Fig. 5b class balance and benchmark
    balance = pd.read_csv("results/figure_source_data_archive/fig5b_dataset_balance_and_pr_baseline.csv") if Path("results/figure_source_data_archive/fig5b_dataset_balance_and_pr_baseline.csv").exists() else pd.read_csv("results/model_evaluation/dataset_audit_11_targets.csv")
    if "target_name" in balance.columns:
        balance = balance.rename(columns={"target_name": "target"})
    if "target" not in balance.columns and "target_name" in balance.columns:
        balance["target"] = balance["target_name"]
    metrics = pd.read_csv("results/model_evaluation/model_benchmark_11_targets.csv")
    if "model" not in metrics.columns:
        metrics = pd.read_csv("results/baseline_models/baseline_model_metrics_11_targets.csv")
    # Use existing source table if it has Chemprop rows, otherwise concatenate Chemprop benchmark from model_evaluation if available.
    source_metrics = pd.read_csv("results/figure_source_data_archive/fig5b_model_benchmark_metrics_concise.csv") if Path("results/figure_source_data_archive/fig5b_model_benchmark_metrics_concise.csv").exists() else pd.read_csv("results/model_evaluation/model_benchmark_11_targets.csv")
    source_metrics = source_metrics[source_metrics["model"].isin(MODEL_MAP)].copy()
    source_metrics["model_short"] = source_metrics["model"].map(MODEL_MAP)
    wide = source_metrics.pivot_table(index="target", columns="model_short", values="normalized_auprc", aggfunc="first").reset_index()
    # Ensure columns in stable order.
    for c in ["Chemprop_MPNN", "RF", "LR", "SVM", "Dummy_prevalence", "LabelShuffled_LogisticRegression"]:
        if c not in wide.columns:
            wide[c] = pd.NA
    # Build class-balance columns robustly.
    balance_cols = [c for c in ["target", "n_test", "n_test_positive", "n_test_negative", "pr_auc_baseline_test"] if c in balance.columns]
    b = balance[balance_cols].copy()
    if "pr_auc_baseline_test" in b.columns:
        b = b.rename(columns={"pr_auc_baseline_test": "test_positive_prevalence"})
    if "test_positive_prevalence" not in b.columns and {"n_test_positive", "n_test"}.issubset(b.columns):
        b["test_positive_prevalence"] = b["n_test_positive"] / b["n_test"]
    fig5b = b.merge(wide, on="target", how="left")
    fig5b["target_order"] = fig5b["target"].map({t: i for i, t in enumerate(TARGET_ORDER)})
    fig5b_columns = [
        "target", "n_test", "n_test_positive", "n_test_negative", "test_positive_prevalence",
        "Chemprop_MPNN", "RF", "LR", "SVM", "Dummy_prevalence", "LabelShuffled_LogisticRegression",
    ]
    fig5b = fig5b.sort_values("target_order")[[c for c in fig5b_columns if c in fig5b.columns]]
    fig5b.to_csv(outdir / "fig5b_class_balance_benchmark.csv", index=False)

    # Fig. 5c similarity-stratified validation. Include target-level values and summary rows.
    sim = pd.read_csv("results/generalisation_validation/similarity_stratified_metrics_chemprop_only.csv")
    sim = sim[sim["model"].eq("Chemprop_MPNN")].copy()
    sim["similarity_bin"] = pd.Categorical(sim["similarity_bin"], categories=SIM_BIN_ORDER, ordered=True)
    keep_cols = ["target", "similarity_bin", "similarity_bin_order", "n", "positives", "negatives", "prevalence", "auroc", "auprc", "normalized_auprc", "mcc"]
    target_rows = sim[keep_cols].copy()
    target_rows.insert(0, "row_type", "target")
    summary = sim.groupby("similarity_bin", observed=False).agg(
        similarity_bin_order=("similarity_bin_order", "first"),
        n=("n", "sum"),
        positives=("positives", "sum"),
        negatives=("negatives", "sum"),
        prevalence=("prevalence", "median"),
        auroc=("auroc", "median"),
        auprc=("auprc", "median"),
        normalized_auprc=("normalized_auprc", "median"),
        mcc=("mcc", "median"),
    ).reset_index()
    summary.insert(0, "target", "median_across_targets")
    summary.insert(0, "row_type", "summary")
    fig5c = pd.concat([target_rows, summary[target_rows.columns]], ignore_index=True)
    fig5c = fig5c.sort_values(["similarity_bin_order", "row_type", "target"])
    fig5c.to_csv(outdir / "fig5c_similarity_stratified.csv", index=False)

    # Fig. 5d BindingDB external validation: primary vs strict.
    ext = pd.read_csv("results/external_validation/overlap_sensitivity/external_overlap_sensitivity_chemprop_metrics.csv")
    ext = ext.copy()
    ext["external_validation_set"] = ext["overlap_removal"].map({
        "training_set_exact_overlap_removed": "training_overlap_removed",
        "all_chembl_exact_overlap_removed": "all_chembl_overlap_removed",
    })
    ext["support_tier"] = ext["target"].map(SUPPORT_TIER)
    ext["target_order"] = ext["target"].map({t: i for i, t in enumerate(EXTERNAL_TARGET_ORDER)})
    ext["external_validation_order"] = ext["external_validation_set"].map({
        "training_overlap_removed": 0,
        "all_chembl_overlap_removed": 1,
    })
    fig5d = ext[[
        "target", "target_order", "support_tier", "external_validation_set", "external_validation_order",
        "n", "positives", "negatives", "prevalence", "auroc", "auprc", "normalized_auprc",
        "balanced_accuracy", "mcc", "f1"
    ]].sort_values(["target_order", "external_validation_order"])
    fig5d.to_csv(outdir / "fig5d_bindingdb_external_validation.csv", index=False)

    # Fig. 5e nomination tiers.
    sel = pd.read_csv("results/prioritisation/selected_compounds_summary.csv")
    delta = pd.read_csv("results/external_validation/overlap_sensitivity/external_overlap_sensitivity_chemprop_delta.csv")
    strict = delta.set_index("target")
    rows = []
    for _, r in sel.iterrows():
        target = r["target"]
        rows.append({
            "target": target,
            "compound_index": r.get("compound_index"),
            "compound_name": r.get("manuscript_selected_name") or r.get("display_name"),
            "rank_within_target": r.get("rank_within_target"),
            "chemprop_mean_score": r.get("mean_score"),
            "chemprop_sd": r.get("sd_score"),
            "max_tanimoto_to_training_set": r.get("max_tanimoto_to_train"),
            "similarity_bin": similarity_bin(float(r.get("max_tanimoto_to_train"))),
            "exact_match_to_training_set": bool(r.get("exact_match_to_training_set")),
            "support_tier": SUPPORT_TIER.get(target),
            "strict_external_n": strict.loc[target, "n__all_chembl_exact_overlap_removed"],
            "strict_external_auroc": strict.loc[target, "auroc__all_chembl_exact_overlap_removed"],
            "strict_external_normalized_auprc": strict.loc[target, "normalized_auprc__all_chembl_exact_overlap_removed"],
            "delta_normalized_auprc_all_minus_train": strict.loc[target, "delta_normalized_auprc_all_minus_train"],
            "biochemical_assay_selected": BIOCHEM_SELECTED.get(target, False),
            "experimentally_tested": EXPERIMENTALLY_TESTED.get(target, False),
            "boundary_case": BOUNDARY_CASE.get(target, False),
        })
    fig5e = pd.DataFrame(rows)
    fig5e["target_order"] = fig5e["target"].map({"MAOB": 0, "AChE": 1, "AR": 2, "EGFR": 3, "COX2": 4})
    fig5e = fig5e.sort_values("target_order").drop(columns=["target_order"])
    fig5e.to_csv(outdir / "fig5e_nomination_tiers.csv", index=False)

    print(f"Wrote revised Fig. 5 source-data files to {outdir}")
    for p in sorted(outdir.glob("fig5*.csv")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
