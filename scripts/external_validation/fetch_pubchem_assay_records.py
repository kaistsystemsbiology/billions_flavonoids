from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from urllib.request import urlopen, Request

import numpy as np
import pandas as pd
from rdkit import Chem

PUG_ASSAY_CSV = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{aid}/CSV"
PUG_CID_SMILES = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cids}/property/CanonicalSMILES/CSV"


def download_text(url: str, timeout: int = 120) -> str:
    req = Request(url, headers={"User-Agent": "flavonoid-ml-validation/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def canon_smiles(smi):
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def fetch_smiles_for_cids(cids, chunk_size=100):
    rows = []
    cids = [str(int(x)) for x in pd.Series(cids).dropna().unique()]
    for i in range(0, len(cids), chunk_size):
        chunk = cids[i:i+chunk_size]
        url = PUG_CID_SMILES.format(cids=",".join(chunk))
        txt = download_text(url)
        tmp = pd.read_csv(pd.io.common.StringIO(txt))
        rows.append(tmp)
        time.sleep(0.2)
    if not rows:
        return pd.DataFrame(columns=["CID", "CanonicalSMILES"])
    out = pd.concat(rows, ignore_index=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aid-map", default="config/pubchem_selected_target_aids_template.csv")
    ap.add_argument("--outdir", default="data/external_validation/pubchem")
    ap.add_argument("--sleep", type=float, default=0.5)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    raw_dir = outdir / "raw_assay_csv"; raw_dir.mkdir(exist_ok=True)
    amap = pd.read_csv(args.aid_map)
    tables = []; status_rows = []
    for _, row in amap.iterrows():
        target = row["target"]; aid = str(row["aid"])
        if aid.startswith("REPLACE") or aid.lower() == "nan":
            status_rows.append({"target": target, "aid": aid, "status": "missing_aid", "records": 0})
            continue
        try:
            url = PUG_ASSAY_CSV.format(aid=aid)
            print(f"[PubChem] {target} AID {aid}")
            txt = download_text(url)
            raw_path = raw_dir / f"{target}_AID{aid}.csv"
            raw_path.write_text(txt, encoding="utf-8")
            assay = pd.read_csv(pd.io.common.StringIO(txt))
            cid_col = "PUBCHEM_CID" if "PUBCHEM_CID" in assay.columns else ("CID" if "CID" in assay.columns else None)
            if cid_col is None:
                status_rows.append({"target": target, "aid": aid, "status": "no_cid_column", "records": 0})
                continue
            value_col = row.get("activity_value_nm_column")
            outcome_col = row.get("outcome_column")
            smiles_table = fetch_smiles_for_cids(assay[cid_col])
            smiles_table = smiles_table.rename(columns={"CID": cid_col, "CanonicalSMILES": "canonical_smiles"})
            assay = assay.merge(smiles_table[[cid_col, "canonical_smiles"]], on=cid_col, how="left")
            if value_col in assay.columns:
                val = pd.to_numeric(assay[value_col], errors="coerce")
                pactivity = 9.0 - np.log10(val)
                label = np.where(pactivity >= 6, 1, np.where(pactivity < 5, 0, np.nan))
            elif outcome_col in assay.columns:
                # Outcome-only assays are weaker; keep but mark pActivity as missing.
                outcome = assay[outcome_col].astype(str).str.lower()
                label = np.where(outcome.str.contains("active"), 1, np.where(outcome.str.contains("inactive"), 0, np.nan))
                pactivity = np.nan
            else:
                status_rows.append({"target": target, "aid": aid, "status": "no_activity_column", "records": 0})
                continue
            out = pd.DataFrame({
                "source": "PubChem",
                "target": target,
                "uniprot_id": row.get("uniprot_id"),
                "compound_id": assay[cid_col].map(lambda x: f"CID{x}"),
                "canonical_smiles": assay["canonical_smiles"].map(canon_smiles),
                "standard_type": row.get("activity_type_column", "PubChemAssay"),
                "standard_value_nm": pd.to_numeric(assay[value_col], errors="coerce") if value_col in assay.columns else np.nan,
                "relation": "=",
                "pActivity": pactivity,
                "label": label,
                "assay_id": f"AID{aid}",
                "reference_id": "PubChem",
                "notes": row.get("notes", ""),
            }).dropna(subset=["canonical_smiles", "label"])
            out["label"] = out["label"].astype(int)
            tables.append(out)
            status_rows.append({"target": target, "aid": aid, "status": "ok", "records": len(out)})
        except Exception as e:
            status_rows.append({"target": target, "aid": aid, "status": f"failed: {type(e).__name__}: {e}", "records": 0})
        time.sleep(args.sleep)
    status = pd.DataFrame(status_rows)
    status.to_csv(outdir / "pubchem_fetch_status.csv", index=False)
    all_df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=["source","target","uniprot_id","compound_id","canonical_smiles","standard_type","standard_value_nm","relation","pActivity","label","assay_id","reference_id","notes"])
    all_df.to_csv(outdir / "../pubchem_external_activity_records_curated.csv", index=False)
    print(f"Wrote {outdir / '../pubchem_external_activity_records_curated.csv'} ({len(all_df)} rows)")

if __name__ == "__main__":
    main()
