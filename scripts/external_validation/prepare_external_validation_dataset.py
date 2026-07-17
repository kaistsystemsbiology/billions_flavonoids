from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, List, Set

import numpy as np
import pandas as pd
from rdkit import Chem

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


def canon_smiles(smi):
    if not isinstance(smi, str) or not smi.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smi)
    except Exception:
        return None
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def pactivity_from_row(row):
    if "pActivity" in row and pd.notna(row["pActivity"]):
        try:
            return float(row["pActivity"])
        except Exception:
            pass
    for col in ["standard_value_nm", "value_nm", "activity_nm"]:
        if col in row and pd.notna(row[col]):
            v = float(row[col])
            if v > 0:
                return 9.0 - math.log10(v)
    return np.nan


def load_external_records(paths: List[str]) -> pd.DataFrame:
    tables = []
    for p in paths:
        path = Path(p)
        if path.exists() and path.stat().st_size > 0:
            tables.append(pd.read_csv(path))
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)


def read_smiles_column(path: Path) -> Set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    df = pd.read_csv(path)
    if "smiles" in df.columns:
        col = "smiles"
    elif "canonical_smiles" in df.columns:
        col = "canonical_smiles"
    else:
        return set()
    return set(df[col].map(canon_smiles).dropna().tolist())


def get_overlap_smiles(chembl_data_dir: Path, target: str, overlap_set: str) -> Set[str]:
    if overlap_set == "none":
        return set()
    if overlap_set == "train":
        return read_smiles_column(chembl_data_dir / target / "train.csv")
    if overlap_set == "all":
        # Prefer all_data.csv, but fall back to the union of train/val/test.
        all_path = chembl_data_dir / target / "all_data.csv"
        smis = read_smiles_column(all_path)
        if smis:
            return smis
        out = set()
        for fn in ["train.csv", "val.csv", "test.csv"]:
            out.update(read_smiles_column(chembl_data_dir / target / fn))
        return out
    raise ValueError(f"Unknown overlap set: {overlap_set}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--external-csv", nargs="+", default=[
        "data/external_validation/bindingdb/bindingdb_external_activity_records_curated.csv",
        "data/external_validation/pubchem_external_activity_records_curated.csv",
    ])
    ap.add_argument("--targets-file", default="config/selected_target_uniprots.csv")
    ap.add_argument("--chembl-data-dir", default="data/processed/chembl_target_datasets")
    ap.add_argument("--outdir", default="results/external_validation")
    ap.add_argument("--overlap-set", choices=["train", "all", "none"], default="train",
                    help="Exact canonical-SMILES overlap set to remove before external validation.")
    ap.add_argument("--keep-overlap", action="store_true",
                    help="Annotate exact overlap but do not remove it. Intended only for diagnostics.")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    targets = read_targets(args.targets_file)
    ext = load_external_records(args.external_csv)
    if ext.empty:
        empty = pd.DataFrame(columns=["source", "target", "canonical_smiles", "pActivity", "label", "status"])
        empty.to_csv(outdir / "external_validation_dataset_prepared.csv", index=False)
        pd.DataFrame([{"status": "no_external_records_found", "records": 0, "overlap_set": args.overlap_set}]).to_csv(outdir / "external_validation_preparation_status.csv", index=False)
        print("No external records found. Wrote empty prepared dataset and status file.")
        return

    if "target" not in ext.columns or "canonical_smiles" not in ext.columns:
        raise ValueError("External CSV must include at least target and canonical_smiles columns.")

    ext = ext[ext["target"].isin(targets)].copy()
    ext["canonical_smiles_original"] = ext["canonical_smiles"]
    ext["canonical_smiles"] = ext["canonical_smiles"].map(canon_smiles)
    ext = ext.dropna(subset=["canonical_smiles"]).copy()
    ext["pActivity"] = ext.apply(pactivity_from_row, axis=1)
    ext = ext.dropna(subset=["pActivity"]).copy()
    ext["label"] = np.where(ext["pActivity"] >= 6, 1, np.where(ext["pActivity"] < 5, 0, np.nan))
    ext = ext.dropna(subset=["label"]).copy()
    ext["label"] = ext["label"].astype(int)

    status_rows = []
    prepared = []
    chembl_data_dir = Path(args.chembl_data_dir)
    for target in targets:
        sub = ext[ext["target"] == target].copy()
        if sub.empty:
            status_rows.append({"target": target, "status": "no_records", "input_records": 0, "prepared_records": 0, "overlap_set": args.overlap_set})
            continue

        # Collapse duplicate external target-SMILES pairs by maximum pActivity,
        # matching the primary ChEMBL curation convention.
        sub = sub.sort_values("pActivity", ascending=False).drop_duplicates(["target", "canonical_smiles"], keep="first")
        before = len(sub)
        overlap_smis = get_overlap_smiles(chembl_data_dir, target, args.overlap_set)
        sub["exact_overlap"] = sub["canonical_smiles"].isin(overlap_smis)
        sub["overlap_set"] = args.overlap_set
        sub["exact_train_overlap"] = False
        if args.overlap_set == "train":
            sub["exact_train_overlap"] = sub["exact_overlap"]
        elif args.overlap_set == "all":
            # also annotate train overlap separately, which helps compare strict
            # sensitivity with the primary train-overlap analysis.
            train_smis = get_overlap_smiles(chembl_data_dir, target, "train")
            sub["exact_train_overlap"] = sub["canonical_smiles"].isin(train_smis)

        if args.keep_overlap or args.overlap_set == "none":
            removed = 0
        else:
            sub = sub[~sub["exact_overlap"]].copy()
            removed = before - len(sub)

        pos = int((sub["label"] == 1).sum())
        neg = int((sub["label"] == 0).sum())
        status = "ok" if pos > 0 and neg > 0 else "insufficient_classes"
        status_rows.append({
            "target": target,
            "status": status,
            "input_records": before,
            "prepared_records": len(sub),
            "positives": pos,
            "negatives": neg,
            "overlap_set": args.overlap_set,
            "exact_overlap_removed": int(removed),
            "exact_train_overlap_removed": int(removed) if args.overlap_set == "train" else int(sub["exact_train_overlap"].sum()) if "exact_train_overlap" in sub.columns else 0,
        })
        prepared.append(sub)

    out = pd.concat(prepared, ignore_index=True) if prepared else pd.DataFrame()
    out.to_csv(outdir / "external_validation_dataset_prepared.csv", index=False)
    pd.DataFrame(status_rows).to_csv(outdir / "external_validation_preparation_status.csv", index=False)
    print(f"Wrote {outdir / 'external_validation_dataset_prepared.csv'} ({len(out)} rows; overlap_set={args.overlap_set})")


if __name__ == "__main__":
    main()
