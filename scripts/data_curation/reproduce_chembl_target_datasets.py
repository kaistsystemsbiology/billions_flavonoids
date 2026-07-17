# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem import inchi
    from rdkit.Chem.Scaffolds import MurckoScaffold
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "RDKit is required. Install with conda, e.g. `conda install -c conda-forge rdkit`."
    ) from exc

try:
    from sklearn.model_selection import GroupShuffleSplit
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "scikit-learn is required. Install with `pip install scikit-learn` or conda."
    ) from exc

LOGGER = logging.getLogger("chembl11_repro")

TARGETS: Dict[str, Dict[str, str]] = {
    "EGFR": {"chembl_id": "CHEMBL203", "uniprot_id": "P00533", "protein_name": "Epidermal growth factor receptor"},
    "ESR1": {"chembl_id": "CHEMBL206", "uniprot_id": "P03372", "protein_name": "Estrogen receptor alpha"},
    "AKT1": {"chembl_id": "CHEMBL4282", "uniprot_id": "P31749", "protein_name": "RAC-alpha serine/threonine-protein kinase"},
    "AR": {"chembl_id": "CHEMBL1871", "uniprot_id": "P10275", "protein_name": "Androgen receptor"},
    "DPP4": {"chembl_id": "CHEMBL284", "uniprot_id": "P27487", "protein_name": "Dipeptidyl peptidase 4"},
    "PPARA": {"chembl_id": "CHEMBL239", "uniprot_id": "Q07869", "protein_name": "Peroxisome proliferator-activated receptor alpha"},
    "AChE": {"chembl_id": "CHEMBL220", "uniprot_id": "P22303", "protein_name": "Acetylcholinesterase"},
    "MAOB": {"chembl_id": "CHEMBL2039", "uniprot_id": "P27338", "protein_name": "Monoamine oxidase B"},
    "COX2": {"chembl_id": "CHEMBL230", "uniprot_id": "P35354", "protein_name": "Prostaglandin G/H synthase 2"},
    "HSP90AA1": {"chembl_id": "CHEMBL3880", "uniprot_id": "P07900", "protein_name": "Heat shock protein HSP 90-alpha"},
    "ADRB1": {"chembl_id": "CHEMBL213", "uniprot_id": "P08588", "protein_name": "Beta-1 adrenergic receptor"},
}

OUTPUT_COLUMNS = ["smiles", "label", "pActivity", "standard_type", "standard_inchi_key"]


def setup_logging(verbose: bool = True) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(asctime)s - %(levelname)s - %(message)s")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(block_size), b""):
            h.update(block)
    return h.hexdigest()


def write_targets_table(outdir: Path) -> Path:
    rows = []
    for name, info in TARGETS.items():
        row = {"target_name": name, **info}
        rows.append(row)
    target_file = ensure_dir(outdir / "config") / "manuscript_11_targets.csv"
    pd.DataFrame(rows).to_csv(target_file, index=False)
    return target_file


def canonicalize_smiles(smiles: object) -> Optional[str]:
    if pd.isna(smiles):
        return None
    text = str(smiles).strip()
    if not text:
        return None
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def safe_inchikey_from_smiles(smiles: object) -> Optional[str]:
    if pd.isna(smiles):
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        return inchi.MolToInchiKey(mol)
    except Exception:
        return None


def get_scaffold(smiles: object) -> str:
    if pd.isna(smiles):
        return "unknown"
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return "unknown"
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return "unknown"


def pactivity_from_value(value: object, units: object = "nM") -> float:
    """Convert standard_value to pActivity. Original notebook used nM only: 9-log10(nM)."""
    try:
        val = float(value)
    except Exception:
        return np.nan
    if not np.isfinite(val) or val <= 0:
        return np.nan
    unit = str(units).strip().lower()
    if unit in {"nm", "nanomolar", "nanomol/l", "nanomole/litre", "nanomole/liter"}:
        return 9.0 - np.log10(val)
    if unit in {"um", "µm", "μm", "micromolar", "micromol/l"}:
        return 6.0 - np.log10(val)
    if unit in {"mm", "millimolar", "millimol/l"}:
        return 3.0 - np.log10(val)
    if unit in {"m", "molar", "mol/l"}:
        return -np.log10(val)
    return np.nan


def extract_chembl_sqlite(
    sqlite_path: Path,
    output_csv: Path,
    activity_types: Sequence[str],
    restrict_to_11_targets: bool = False,
) -> pd.DataFrame:
    """Extract raw ChEMBL activity records using the original SQL logic."""
    if not sqlite_path.exists():
        raise FileNotFoundError(f"ChEMBL SQLite database not found: {sqlite_path}")

    activity_type_sql = ", ".join([f"'{x.lower()}'" for x in activity_types])
    target_filter = ""
    if restrict_to_11_targets:
        target_ids = ", ".join([f"'{v['chembl_id']}'" for v in TARGETS.values()])
        target_filter = f"\n    AND t.chembl_id IN ({target_ids})"

    query = f"""
SELECT
    cs.canonical_smiles,
    cs.standard_inchi_key,
    m.chembl_id AS molecule_chembl_id,
    t.chembl_id AS target_chembl_id,
    csq.accession AS uniprot_id,
    a.assay_id,
    a.activity_id,
    a.standard_type,
    a.standard_value,
    a.standard_units,
    a.standard_relation,
    a.activity_comment,
    a.data_validity_comment,
    a.potential_duplicate,
    ass.confidence_score,
    ass.assay_type
FROM activities a
JOIN assays ass ON a.assay_id = ass.assay_id
JOIN molecule_dictionary m ON a.molregno = m.molregno
JOIN compound_structures cs ON m.molregno = cs.molregno
JOIN target_dictionary t ON ass.tid = t.tid
JOIN target_components tc ON t.tid = tc.tid
JOIN component_sequences csq ON tc.component_id = csq.component_id
WHERE LOWER(a.standard_type) IN ({activity_type_sql})
    AND a.standard_value IS NOT NULL
    AND a.standard_units = 'nM'
    AND a.standard_relation = '='
    AND (a.activity_comment IS NULL OR LOWER(a.activity_comment) NOT IN ('inconclusive', 'not determined', 'uncertain'))
    AND (a.data_validity_comment IS NULL OR LOWER(a.data_validity_comment) NOT IN ('outside typical range', 'potential author error'))
    AND a.potential_duplicate = 0
    AND ass.confidence_score >= 6
    AND ass.assay_type = 'B'
    {target_filter}
"""
    LOGGER.info("Reading ChEMBL SQLite database: %s", sqlite_path)
    with sqlite3.connect(sqlite_path) as conn:
        df = pd.read_sql_query(query, conn)
    ensure_dir(output_csv.parent)
    df.to_csv(output_csv, index=False)
    LOGGER.info("Wrote raw ChEMBL export: %s rows -> %s", len(df), output_csv)
    return df


def preprocess_chembl_export(
    input_csv: Path,
    output_csv: Path,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Reproduce original 8-data_preprocessing_chembl.ipynb logic."""
    df = pd.read_csv(input_csv)
    required = {"canonical_smiles", "standard_inchi_key", "uniprot_id", "molecule_chembl_id", "target_chembl_id", "standard_type"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    if "pActivity" not in df.columns:
        if "standard_value" not in df.columns:
            raise ValueError("Input must contain either pActivity or standard_value.")
        units = df["standard_units"] if "standard_units" in df.columns else "nM"
        df["pActivity"] = [pactivity_from_value(v, u) for v, u in zip(df["standard_value"], units)]

    # Original notebook: maximum pActivity per molecule_chembl_id-target_chembl_id.
    df["pActivity"] = pd.to_numeric(df["pActivity"], errors="coerce")
    df = df.dropna(subset=["pActivity", "canonical_smiles", "molecule_chembl_id", "target_chembl_id"])
    df_sorted = df.sort_values(["molecule_chembl_id", "target_chembl_id", "pActivity"], ascending=[True, True, False])
    df = df_sorted.drop_duplicates(subset=["molecule_chembl_id", "target_chembl_id"], keep="first").reset_index(drop=True)

    LOGGER.info("Canonicalizing %s unique SMILES", df["canonical_smiles"].nunique())
    unique_smiles = pd.Series(df["canonical_smiles"].dropna().unique(), name="canonical_smiles")
    cleaned = unique_smiles.map(canonicalize_smiles)
    smi_map = pd.DataFrame({"canonical_smiles": unique_smiles, "cleaned_smiles": cleaned})
    smi_map = smi_map[smi_map["cleaned_smiles"].notna()]

    df_new = df.merge(smi_map, on="canonical_smiles", how="left")
    df_new = df_new[df_new["cleaned_smiles"].notna()].copy()
    df_new["canonical_smiles"] = df_new["cleaned_smiles"]

    out_cols = ["canonical_smiles", "standard_inchi_key", "uniprot_id", "molecule_chembl_id", "target_chembl_id", "standard_type", "pActivity"]
    out = df_new[out_cols].copy()
    ensure_dir(output_csv.parent)
    out.to_csv(output_csv, index=False)
    LOGGER.info("Wrote preprocessed ChEMBL table: %s rows -> %s", len(out), output_csv)
    return out


def make_binary_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label"] = -1
    df.loc[df["pActivity"] >= 6, "label"] = 1
    df.loc[df["pActivity"] < 5, "label"] = 0
    return df[df["label"] != -1].copy()


def scaffold_split(output_df: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reproduce original target script using GroupShuffleSplit over Murcko scaffolds."""
    df = output_df.copy()
    df["scaffold"] = df["smiles"].map(get_scaffold)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, temp_idx = next(gss.split(df, groups=df["scaffold"]))
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df["scaffold"]))
    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    return (
        train_df.drop(columns=["scaffold"], errors="ignore"),
        val_df.drop(columns=["scaffold"], errors="ignore"),
        test_df.drop(columns=["scaffold"], errors="ignore"),
    )


def build_target_datasets(
    processed_csv: Path,
    output_dir: Path,
    activity_types: Sequence[str],
    smiles_dedup_rule: str = "original_keep_first",
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build 11 target all_data/train/val/test files."""
    df = pd.read_csv(processed_csv)
    df["pActivity"] = pd.to_numeric(df["pActivity"], errors="coerce")
    activity_types_upper = {x.upper() for x in activity_types}
    id_to_name = {v["chembl_id"]: k for k, v in TARGETS.items()}

    target_root = ensure_dir(output_dir / "target_datasets")
    logs: List[Dict[str, object]] = []
    audits: List[Dict[str, object]] = []

    for chembl_id, target_name in id_to_name.items():
        sub_raw = df[df["target_chembl_id"] == chembl_id].copy()
        n_raw_target_records = len(sub_raw)
        sub = sub_raw.copy()
        sub = sub.dropna(subset=["canonical_smiles", "pActivity"])
        sub = sub[sub["standard_type"].astype(str).str.upper().isin(activity_types_upper)].copy()
        sub = sub[(sub["pActivity"] > 2) & (sub["pActivity"] < 12)].copy()
        sub["valid_smiles"] = sub["canonical_smiles"].map(lambda x: Chem.MolFromSmiles(str(x)) is not None)
        sub = sub[sub["valid_smiles"]].copy()
        n_after_cleaning = len(sub)

        labelled = make_binary_labels(sub)
        n_intermediate_removed = n_after_cleaning - len(labelled)

        if smiles_dedup_rule == "original_keep_first":
            deduped = labelled.drop_duplicates(subset="canonical_smiles", keep="first").copy()
        elif smiles_dedup_rule == "max_pactivity":
            deduped = labelled.sort_values("pActivity", ascending=False).drop_duplicates("canonical_smiles", keep="first").copy()
        else:
            raise ValueError(f"Unknown smiles_dedup_rule: {smiles_dedup_rule}")

        output_df = deduped[["canonical_smiles", "label", "pActivity", "standard_type", "standard_inchi_key"]].copy()
        output_df = output_df.rename(columns={"canonical_smiles": "smiles"})
        output_df = output_df[OUTPUT_COLUMNS]

        train_df, val_df, test_df = scaffold_split(output_df, seed=seed)

        target_dir = ensure_dir(target_root / target_name)
        output_df.to_csv(target_dir / "all_data.csv", index=False)
        train_df.to_csv(target_dir / "train.csv", index=False)
        val_df.to_csv(target_dir / "val.csv", index=False)
        test_df.to_csv(target_dir / "test.csv", index=False)

        for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
            audits.append({
                "target": target_name,
                "chembl_id": chembl_id,
                "split": split_name,
                "n_total": len(split_df),
                "n_active": int((split_df["label"] == 1).sum()),
                "n_inactive": int((split_df["label"] == 0).sum()),
                "positive_prevalence_or_pr_baseline": float((split_df["label"] == 1).mean()) if len(split_df) else np.nan,
            })

        logs.append({
            "target": target_name,
            "chembl_id": chembl_id,
            "n_raw_target_records": n_raw_target_records,
            "n_after_basic_cleaning": n_after_cleaning,
            "n_intermediate_removed_5_to_6": int(n_intermediate_removed),
            "n_after_smiles_dedup": len(output_df),
            "n_active_total": int((output_df["label"] == 1).sum()),
            "n_inactive_total": int((output_df["label"] == 0).sum()),
            "train_n": len(train_df),
            "val_n": len(val_df),
            "test_n": len(test_df),
            "test_positive_prevalence_or_pr_baseline": float((test_df["label"] == 1).mean()) if len(test_df) else np.nan,
            "activity_types_used": ",".join(activity_types),
            "smiles_dedup_rule": smiles_dedup_rule,
        })

    logs_df = pd.DataFrame(logs)
    audit_df = pd.DataFrame(audits)
    return logs_df, audit_df


def row_set(df: pd.DataFrame, cols: Sequence[str]) -> set:
    normalized = df[list(cols)].copy()
    if "pActivity" in normalized.columns:
        normalized["pActivity"] = pd.to_numeric(normalized["pActivity"], errors="coerce").round(10)
    return set(map(tuple, normalized.to_numpy()))


def compare_against_reference(generated_dir: Path, reference_dir: Path) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        for split in ["all_data", "train", "val", "test"]:
            gen_file = generated_dir / "target_datasets" / target / f"{split}.csv"
            ref_file = reference_dir / target / f"{split}.csv"
            if not gen_file.exists() or not ref_file.exists():
                rows.append({"target": target, "split": split, "status": "missing_file", "generated_file": str(gen_file), "reference_file": str(ref_file)})
                continue
            gen = pd.read_csv(gen_file)
            ref = pd.read_csv(ref_file)
            common_cols = [c for c in ref.columns if c in gen.columns]
            gen_set = row_set(gen, common_cols)
            ref_set = row_set(ref, common_cols)
            rows.append({
                "target": target,
                "split": split,
                "status": "matched" if gen_set == ref_set else "different",
                "generated_rows": len(gen),
                "reference_rows": len(ref),
                "common_rows_setwise": len(gen_set & ref_set),
                "generated_only_rows": len(gen_set - ref_set),
                "reference_only_rows": len(ref_set - gen_set),
                "same_shape": gen.shape == ref.shape,
                "same_columns": list(gen.columns) == list(ref.columns),
            })
    return pd.DataFrame(rows)



def _to_markdown_or_string(df: pd.DataFrame, index: bool = False) -> str:
    """Return a Markdown table when tabulate is available, otherwise a plain text table.

    pandas.DataFrame.to_markdown requires the optional tabulate package. The fallback
    keeps the curation workflow reproducible even in minimal Python environments.
    """
    try:
        return df.to_markdown(index=index)
    except ImportError:
        return df.to_string(index=index)

def write_report(
    outdir: Path,
    source_description: str,
    logs_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    comparison_df: Optional[pd.DataFrame],
    activity_types: Sequence[str],
    smiles_dedup_rule: str,
) -> Path:
    n_targets = len(TARGETS)
    matched = None
    if comparison_df is not None and len(comparison_df):
        matched = int((comparison_df["status"] == "matched").sum())
        total = len(comparison_df)
    else:
        total = None

    lines = []
    lines.append("# ChEMBL 11-target data-curation reproduction report\n")
    lines.append(f"Source used: `{source_description}`\n")
    lines.append(f"Targets: {', '.join(TARGETS.keys())}\n")
    lines.append(f"Activity types used: `{','.join(activity_types)}`\n")
    lines.append(f"SMILES deduplication rule: `{smiles_dedup_rule}`\n")
    lines.append("\n## Reproduction status\n")
    if matched is not None:
        lines.append(f"Matched files against reference: {matched}/{total}.\n")
        if matched != total:
            lines.append("Some generated files differ from the reference. Inspect `reproduction_comparison_against_reference.csv`.\n")
        else:
            lines.append("All generated `all_data/train/val/test` files matched the reference set-wise.\n")
    else:
        lines.append("No reference directory was provided; generated datasets were not compared against deposited splits.\n")

    lines.append("\n## Dataset audit summary\n")
    show_cols = ["target", "n_after_smiles_dedup", "n_active_total", "n_inactive_total", "train_n", "val_n", "test_n", "test_positive_prevalence_or_pr_baseline"]
    lines.append(_to_markdown_or_string(logs_df[show_cols], index=False))
    lines.append("\n\n## Notes\n")
    lines.append("- The default settings intentionally reproduce the original deposited datasets. They include `Km` because the original SQL query did. For a stricter sensitivity analysis, rerun with `--activity-types IC50,EC50,Ki,Kd`.\n")
    lines.append("- The full raw ChEMBL export requires the local ChEMBL 35 SQLite database. If only `chembl_smis_pic50_processed.csv` is available, the target datasets can be reproduced, but the upstream SQL extraction cannot be independently rerun in the current environment.\n")

    report_file = ensure_dir(outdir / "reports") / "data_curation_report.md"
    report_file.write_text("".join(lines), encoding="utf-8")
    return report_file


def write_manifest(outdir: Path) -> Path:
    rows = []
    for path in sorted(outdir.rglob("*")):
        if path.is_file():
            rows.append({
                "relative_path": str(path.relative_to(outdir)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    manifest = outdir / "MANIFEST_SHA256.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce ChEMBL 35 11-target data curation and splits.")
    parser.add_argument("--chembl-sqlite", type=Path, default=None, help="Optional local ChEMBL 35 SQLite database path.")
    parser.add_argument("--extracted-csv", type=Path, default=None, help="Optional raw ChEMBL export CSV, e.g. chembl_ic50_data_01.csv.")
    parser.add_argument("--processed-csv", type=Path, default=None, help="Optional preprocessed CSV, e.g. chembl_smis_pic50_processed.csv.")
    parser.add_argument("--reference-processed-dir", type=Path, default=None, help="Optional reference data/processed directory containing target split files.")
    parser.add_argument("--outdir", type=Path, default=Path("results/reproduce_chembl_11targets"), help="Output directory.")
    parser.add_argument("--activity-types", default="IC50,EC50,Ki,Kd,Km", help="Comma-separated activity types. Default reproduces the original pipeline.")
    parser.add_argument("--smiles-dedup-rule", choices=["original_keep_first", "max_pactivity"], default="original_keep_first", help="Default reproduces the original target script.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for scaffold split.")
    parser.add_argument("--restrict-sql-to-11-targets", action="store_true", help="Restrict SQL extraction to the 11 manuscript targets.")
    parser.add_argument("--quiet", action="store_true", help="Reduce logging output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(verbose=not args.quiet)
    outdir = ensure_dir(args.outdir)
    raw_dir = ensure_dir(outdir / "raw")
    reports_dir = ensure_dir(outdir / "reports")
    write_targets_table(outdir)

    activity_types = [x.strip() for x in args.activity_types.split(",") if x.strip()]

    source_description = ""
    processed_csv: Optional[Path] = None

    if args.chembl_sqlite is not None:
        extracted_csv = raw_dir / "chembl_ic50_data_01.csv"
        extract_chembl_sqlite(args.chembl_sqlite, extracted_csv, activity_types=activity_types, restrict_to_11_targets=args.restrict_sql_to_11_targets)
        processed_csv = raw_dir / "chembl_smis_pic50_processed.csv"
        preprocess_chembl_export(extracted_csv, processed_csv)
        source_description = f"ChEMBL SQLite database {args.chembl_sqlite}"
    elif args.extracted_csv is not None:
        processed_csv = raw_dir / "chembl_smis_pic50_processed.csv"
        preprocess_chembl_export(args.extracted_csv, processed_csv)
        source_description = f"raw ChEMBL export CSV {args.extracted_csv}"
    elif args.processed_csv is not None:
        processed_csv = args.processed_csv
        source_description = f"preprocessed ChEMBL CSV {args.processed_csv}"
    else:
        raise SystemExit("Provide one of --chembl-sqlite, --extracted-csv or --processed-csv.")

    logs_df, audit_df = build_target_datasets(
        processed_csv=processed_csv,
        output_dir=outdir,
        activity_types=activity_types,
        smiles_dedup_rule=args.smiles_dedup_rule,
        seed=args.seed,
    )

    logs_file = reports_dir / "curation_log_11targets.csv"
    audit_file = reports_dir / "dataset_audit_11targets.csv"
    logs_df.to_csv(logs_file, index=False)
    audit_df.to_csv(audit_file, index=False)
    LOGGER.info("Wrote curation log: %s", logs_file)
    LOGGER.info("Wrote dataset audit: %s", audit_file)

    comparison_df = None
    if args.reference_processed_dir is not None:
        comparison_df = compare_against_reference(outdir, args.reference_processed_dir)
        comparison_file = reports_dir / "reproduction_comparison_against_reference.csv"
        comparison_df.to_csv(comparison_file, index=False)
        LOGGER.info("Wrote reproduction comparison: %s", comparison_file)

    report_file = write_report(outdir, source_description, logs_df, audit_df, comparison_df, activity_types, args.smiles_dedup_rule)
    LOGGER.info("Wrote markdown report: %s", report_file)

    manifest = write_manifest(outdir)
    LOGGER.info("Wrote SHA256 manifest: %s", manifest)

    print("\nDone.")
    print(f"Output directory: {outdir}")
    if comparison_df is not None:
        n_matched = int((comparison_df["status"] == "matched").sum())
        print(f"Reference comparison: {n_matched}/{len(comparison_df)} files matched set-wise")
    print(f"Report: {report_file}")


if __name__ == "__main__":
    main()
