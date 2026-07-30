from pathlib import Path
import argparse

import numpy as np
import pandas as pd


TARGET_ORDER_EXTERNAL = ["AR", "EGFR", "COX2", "MAOB", "AChE"]

MODEL_COLUMNS = {
    "Chemprop_MPNN": "Chemprop normalized AUPRC",
    "MorganFP_RandomForest_balanced": "RF normalized AUPRC",
    "MorganFP_LogisticRegression_balanced": "LR normalized AUPRC",
    "MorganFP_LinearSVM_balanced": "SVM normalized AUPRC",
    "Dummy_prevalence": "Dummy normalized AUPRC",
    "LabelShuffled_LogisticRegression": "Shuffled normalized AUPRC",
}

SIMILARITY_ORDER = ["<0.30", "0.30-0.50", "0.50-0.70", ">=0.70"]

SIMILARITY_DISPLAY = {
    "<0.30": "<0.30",
    "0.30-0.50": "0.30–0.50",
    "0.50-0.70": "0.50–0.70",
    ">=0.70": "≥0.70",
}


def read_targets(path: Path):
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


def normalise_similarity_bin(value):
    return (
        str(value).strip()
        .replace("–", "-")
        .replace("≥", ">=")
    )


def similarity_bin_from_value(value):
    value = float(value)
    if value < 0.30:
        return "<0.30"
    if value < 0.50:
        return "0.30–0.50"
    if value < 0.70:
        return "0.50–0.70"
    return "≥0.70"


def parse_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {
        "1", "true", "yes", "y"
    }


def build_fig5a(args, benchmark, annotations, prioritisation):
    targets = read_targets(Path(args.targets_file))
    flavonoids = pd.read_csv(args.flavonoids)

    checkpoints = list(
        Path(args.chemprop_models_dir).glob("**/model.pt")
    )

    if len(checkpoints) % len(targets) != 0:
        raise ValueError(
            "Chemprop checkpoint count is not divisible by target count."
        )

    baseline_rows = benchmark[
        ~benchmark["model"].eq("Chemprop_MPNN")
    ]

    rows = [
        ("targets", len(targets)),
        ("flavonoids", len(flavonoids)),
        ("compound_target_scores", len(prioritisation)),
        (
            "chemprop_seed_models_per_target",
            len(checkpoints) // len(targets),
        ),
        (
            "external_validation_targets",
            annotations["target"].nunique(),
        ),
        ("initial_model_nominations", len(annotations)),
        (
            "biochemical_validation_targets",
            int(
                annotations[
                    "biochemical_assay_selected"
                ].map(parse_bool).sum()
            ),
        ),
        (
            "baseline_control_model_target_combinations",
            len(baseline_rows),
        ),
    ]

    return pd.DataFrame(rows, columns=["metric", "value"])


def build_fig5b(benchmark):
    required_models = set(MODEL_COLUMNS)
    observed_models = set(
        benchmark["model"].dropna().astype(str)
    )

    missing = sorted(required_models - observed_models)
    if missing:
        raise ValueError(
            f"Benchmark is missing models: {missing}"
        )

    counts = (
        benchmark[
            benchmark["model"].eq("Chemprop_MPNN")
        ]
        .set_index("target")
    )

    wide = (
        benchmark[
            benchmark["model"].isin(required_models)
        ]
        .pivot(
            index="target",
            columns="model",
            values="normalized_auprc",
        )
        .rename(columns=MODEL_COLUMNS)
    )

    target_order = (
        counts["prevalence"]
        .sort_values(ascending=False)
        .index
        .tolist()
    )

    rows = []
    for target in target_order:
        rows.append(
            {
                "Target": target,
                "Test n": int(counts.loc[target, "n"]),
                "Positives": int(
                    counts.loc[target, "positives"]
                ),
                "Negatives": int(
                    counts.loc[target, "negatives"]
                ),
                "Positive prevalence / PR-AUC baseline":
                    float(
                        counts.loc[
                            target,
                            "pr_auc_baseline",
                        ]
                    ),
                **{
                    output_column: float(
                        wide.loc[target, output_column]
                    )
                    for output_column in MODEL_COLUMNS.values()
                },
            }
        )

    return pd.DataFrame(rows)


def build_fig5c(similarity):
    if "model" in similarity.columns:
        similarity = similarity[
            similarity["model"].eq("Chemprop_MPNN")
        ].copy()

    similarity["normalised_bin"] = (
        similarity["similarity_bin"]
        .map(normalise_similarity_bin)
    )

    rows = []
    for bin_name in SIMILARITY_ORDER:
        subset = similarity[
            similarity["normalised_bin"].eq(bin_name)
        ]

        if subset.empty:
            raise ValueError(
                f"No Chemprop rows for similarity bin {bin_name}"
            )

        rows.append(
            {
                "Similarity bin":
                    SIMILARITY_DISPLAY[bin_name],
                "Total n across targets":
                    int(subset["n"].sum()),
                "Median normalized AUPRC":
                    float(
                        pd.to_numeric(
                            subset["normalized_auprc"],
                            errors="coerce",
                        ).median()
                    ),
                "Median AUROC":
                    float(
                        pd.to_numeric(
                            subset["auroc"],
                            errors="coerce",
                        ).median()
                    ),
            }
        )

    return pd.DataFrame(rows)


def build_fig5d(external_metrics, external_delta):
    overlap_map = {
        "training_set_exact_overlap_removed":
            "train_exact_overlap_removed",
        "train_exact_overlap_removed":
            "train_exact_overlap_removed",
        "all_chembl_exact_overlap_removed":
            "all_chembl_exact_overlap_removed",
    }

    external_metrics = external_metrics.copy()
    external_metrics["canonical_overlap"] = (
        external_metrics["overlap_removal"].map(overlap_map)
    )

    if external_metrics["canonical_overlap"].isna().any():
        bad = external_metrics.loc[
            external_metrics["canonical_overlap"].isna(),
            "overlap_removal",
        ].unique()
        raise ValueError(
            f"Unknown overlap labels: {bad.tolist()}"
        )

    delta_map = {
        str(row["target"]): float(
            row["delta_normalized_auprc_all_minus_train"]
        )
        for _, row in external_delta.iterrows()
    }

    rows = []
    for target in TARGET_ORDER_EXTERNAL:
        for overlap in [
            "train_exact_overlap_removed",
            "all_chembl_exact_overlap_removed",
        ]:
            subset = external_metrics[
                external_metrics["target"].eq(target)
                & external_metrics[
                    "canonical_overlap"
                ].eq(overlap)
            ]

            if len(subset) != 1:
                raise ValueError(
                    f"Expected one external row for "
                    f"{target}/{overlap}; found {len(subset)}"
                )

            row = subset.iloc[0]
            rows.append(
                {
                    "Target": target,
                    "Overlap removal": overlap,
                    "n": int(row["n"]),
                    "Positives": int(row["positives"]),
                    "Negatives": int(row["negatives"]),
                    "Prevalence": round(
                        float(row["prevalence"]), 6
                    ),
                    "AUROC": round(float(row["auroc"]), 6),
                    "AUPRC": round(float(row["auprc"]), 6),
                    "Normalized AUPRC": round(
                        float(row["normalized_auprc"]), 6
                    ),
                    "MCC": round(float(row["mcc"]), 6),
                    "Delta normalized AUPRC vs primary":
                        (
                            np.nan
                            if overlap
                            == "train_exact_overlap_removed"
                            else round(delta_map[target], 6)
                        ),
                }
            )

    return pd.DataFrame(rows)


def build_fig5e(
    prioritisation,
    annotations,
    external_metrics,
    external_delta,
):
    external_metrics = external_metrics.copy()
    external_metrics["canonical_overlap"] = (
        external_metrics["overlap_removal"].map(
            {
                "training_set_exact_overlap_removed":
                    "train_exact_overlap_removed",
                "train_exact_overlap_removed":
                    "train_exact_overlap_removed",
                "all_chembl_exact_overlap_removed":
                    "all_chembl_exact_overlap_removed",
            }
        )
    )

    strict = external_metrics[
        external_metrics[
            "canonical_overlap"
        ].eq("all_chembl_exact_overlap_removed")
    ].set_index("target")

    delta_map = {
        str(row["target"]): float(
            row["delta_normalized_auprc_all_minus_train"]
        )
        for _, row in external_delta.iterrows()
    }

    rows = []
    annotations = annotations.sort_values("order")

    for _, annotation in annotations.iterrows():
        compound_id = str(annotation["compound_id"])
        target = str(annotation["target"])

        subset = prioritisation[
            prioritisation["compound_id"].eq(compound_id)
            & prioritisation["target_name"].eq(target)
        ]

        if len(subset) != 1:
            raise ValueError(
                f"Expected one prioritisation row for "
                f"{compound_id}/{target}; found {len(subset)}"
            )

        if target not in strict.index:
            raise KeyError(
                f"No strict external Chemprop metric for {target}"
            )

        priority = subset.iloc[0]
        strict_row = strict.loc[target]
        max_tanimoto = float(
            priority["max_tanimoto_to_train"]
        )

        rows.append(
            {
                "Compound":
                    str(annotation["compound_display"]),
                "Target": target,
                "Rank": int(priority["rank"]),
                "Mean score": round(
                    float(priority["mean_score"]), 3
                ),
                "Ensemble SD": round(
                    float(priority["sd_score"]), 3
                ),
                "Max Tanimoto to training set": round(
                    max_tanimoto, 3
                ),
                "Similarity bin":
                    similarity_bin_from_value(max_tanimoto),
                "Exact training match":
                    bool(max_tanimoto >= 1.0 - 1e-12),
                "Strict AUROC": round(
                    float(strict_row["auroc"]), 3
                ),
                "Strict normalized AUPRC": round(
                    float(
                        strict_row["normalized_auprc"]
                    ),
                    3,
                ),
                "Delta normalized AUPRC": round(
                    delta_map[target], 3
                ),
                "Support tier":
                    int(annotation["support_tier"]),
                "Strict external support":
                    parse_bool(
                        annotation[
                            "strict_external_support"
                        ]
                    ),
                "Biochemical assay selected":
                    parse_bool(
                        annotation[
                            "biochemical_assay_selected"
                        ]
                    ),
                "Experimentally tested":
                    parse_bool(
                        annotation[
                            "experimentally_tested"
                        ]
                    ),
                "Boundary case":
                    parse_bool(
                        annotation["boundary_case"]
                    ),
            }
        )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        default=(
            "results/model_evaluation/"
            "model_benchmark_11_targets.csv"
        ),
    )
    parser.add_argument(
        "--similarity",
        default=(
            "results/generalisation_validation/"
            "similarity_stratified_metrics_chemprop_only.csv"
        ),
    )
    parser.add_argument(
        "--external-metrics",
        default=(
            "results/external_validation/overlap_sensitivity/"
            "external_overlap_sensitivity_chemprop_metrics.csv"
        ),
    )
    parser.add_argument(
        "--external-delta",
        default=(
            "results/external_validation/overlap_sensitivity/"
            "external_overlap_sensitivity_chemprop_delta.csv"
        ),
    )
    parser.add_argument(
        "--prioritisation",
        default=(
            "results/prioritisation/"
            "flavonoid_library_1146_prioritisation_table.csv"
        ),
    )
    parser.add_argument(
        "--annotations",
        default="config/fig5_nomination_annotations.csv",
    )
    parser.add_argument(
        "--targets-file",
        default="config/manuscript_targets.txt",
    )
    parser.add_argument(
        "--flavonoids",
        default=(
            "data/inference/"
            "flavonoid_library_1146_smiles.csv"
        ),
    )
    parser.add_argument(
        "--chemprop-models-dir",
        default="models/chemprop",
    )
    parser.add_argument(
        "--outdir",
        default="results/figure_source_data_reproduced",
    )
    args = parser.parse_args()

    benchmark = pd.read_csv(args.benchmark)
    similarity = pd.read_csv(args.similarity)
    external_metrics = pd.read_csv(args.external_metrics)
    external_delta = pd.read_csv(args.external_delta)
    prioritisation = pd.read_csv(args.prioritisation)
    annotations = pd.read_csv(args.annotations)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "fig5a_workflow_counts.csv":
            build_fig5a(
                args,
                benchmark,
                annotations,
                prioritisation,
            ),
        "fig5b_class_balance_benchmark.csv":
            build_fig5b(benchmark),
        "fig5c_similarity_stratified.csv":
            build_fig5c(similarity),
        "fig5d_bindingdb_external_validation.csv":
            build_fig5d(
                external_metrics,
                external_delta,
            ),
        "fig5e_nomination_tiers.csv":
            build_fig5e(
                prioritisation,
                annotations,
                external_metrics,
                external_delta,
            ),
    }

    for filename, dataframe in outputs.items():
        path = outdir / filename
        dataframe.to_csv(path, index=False)
        print(
            f"Wrote {path}: "
            f"{len(dataframe)} rows × "
            f"{len(dataframe.columns)} columns"
        )


if __name__ == "__main__":
    main()
