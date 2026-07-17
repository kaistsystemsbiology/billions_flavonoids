from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlencode
from urllib.request import urlopen, Request

import pandas as pd

BINDINGDB_API = "https://bindingdb.org/rest/getLigandsByUniprots"
AFFINITY_TYPES = {"IC50", "Ki", "Kd", "EC50"}


def iter_dicts(obj: Any):
    """Yield every dictionary contained in a nested JSON-like object."""
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from iter_dicts(v)
    elif isinstance(obj, list):
        for x in obj:
            yield from iter_dicts(x)


def find_first(d: Dict[str, Any], candidates: Iterable[str]):
    lower = {str(k).lower(): k for k in d.keys()}
    for cand in candidates:
        key = lower.get(cand.lower())
        if key is not None:
            return d.get(key)
    return None


def parse_affinity_value(x) -> Tuple[float, str]:
    """Parse BindingDB affinity value into numeric nM and relation.

    Returns
    -------
    value_nm : float
        Numeric value after removing relation symbols. NaN if not parseable.
    relation : str
        One of '=', '<', '<=', '>', '>=', '~' or ''.
    """
    if x is None:
        return math.nan, ""
    if isinstance(x, (int, float)):
        return float(x), "="
    s = str(x).strip().replace(",", "")
    relation = "="
    m = re.match(r"^\s*(<=|>=|<|>|=|~|≤|≥)\s*(.*)$", s)
    if m:
        relation = m.group(1)
        s = m.group(2).strip()
    s = re.sub(r"[^0-9eE+\-.]", "", s)
    try:
        value = float(s)
    except Exception:
        value = math.nan
    relation = {"≤": "<=", "≥": ">="}.get(relation, relation)
    return value, relation


def label_from_relation(value_nm: float, relation: str) -> Optional[int]:
    """Assign a manuscript-consistent label only when it is unambiguous.

    Manuscript thresholds:
    * active if pActivity >= 6, equivalent to activity <= 1,000 nM.
    * inactive if pActivity < 5, equivalent to activity > 10,000 nM.
    * 1,000 nM < activity <= 10,000 nM is intermediate/ambiguous.

    For inequalities, only safe labels are assigned:
    * '<= 1000' or '< 1000' is active.
    * '> 10000' or '>= 10000' is inactive.
    Other inequality records are left unlabeled.
    """
    if not math.isfinite(value_nm) or value_nm <= 0:
        return None
    rel = relation or "="
    if rel in ["=", "~"]:
        p = 9.0 - math.log10(value_nm)
        if p >= 6:
            return 1
        if p < 5:
            return 0
        return None
    if rel in ["<", "<="]:
        # Actual value is lower than/equal to value_nm. It is safely active if
        # the upper bound itself is active.
        if value_nm <= 1000:
            return 1
        return None
    if rel in [">", ">="]:
        # Actual value is greater than/equal to value_nm. It is safely inactive
        # if the lower bound itself is inactive.
        if value_nm > 10000:
            return 0
        return None
    return None


def pactivity_from_value(value_nm: float) -> float:
    if not math.isfinite(value_nm) or value_nm <= 0:
        return math.nan
    return 9.0 - math.log10(value_nm)


def extract_records(raw: Any, target: str, uniprot: str, source_url: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    labelled_rows: List[Dict[str, Any]] = []
    parsed_rows: List[Dict[str, Any]] = []

    for d in iter_dicts(raw):
        # BindingDB getLigandsByUniprots currently uses 'smile' singular.
        smiles = find_first(d, [
            "smile", "SMILE", "smiles", "SMILES", "Ligand SMILES", "Ligand_SMILES",
            "monomerSMILES", "monomerSmiles", "monomer_smiles"
        ])
        if not smiles:
            continue

        affinity_type = find_first(d, [
            "affinity_type", "affinityType", "Affinity Type", "type", "measurement", "Measurement"
        ])
        affinity_value = find_first(d, [
            "affinity", "affinity_value", "value", "IC50", "Ki", "Kd", "EC50", "affinityValue"
        ])
        if affinity_type is None:
            # BindingDB can also return separate fields such as IC50/Ki/Kd.
            for t in ["IC50", "Ki", "Kd", "EC50"]:
                val = find_first(d, [t, t.lower()])
                if val is not None:
                    affinity_type = t
                    affinity_value = val
                    break

        affinity_type_str = str(affinity_type).strip() if affinity_type is not None else ""
        if affinity_type_str not in AFFINITY_TYPES:
            continue

        value_nm, relation = parse_affinity_value(affinity_value)
        pactivity = pactivity_from_value(value_nm)
        label = label_from_relation(value_nm, relation)

        base = {
            "source": "BindingDB",
            "target": target,
            "uniprot_id": uniprot,
            "compound_id": find_first(d, [
                "monomerid", "monomerID", "monomer_id", "Ligand ID",
                "bindingdb_ligand_id", "BindingDB MonomerID"
            ]),
            "canonical_smiles": smiles,
            "standard_type": affinity_type_str,
            "standard_value_raw": affinity_value,
            "standard_value_nm": value_nm,
            "relation": relation,
            "pActivity": pactivity,
            "label": label,
            "assay_id": find_first(d, ["assay_id", "assayID", "BindingDB Reactant_set_id", "reactant_set_id"]),
            "reference_id": find_first(d, ["PMID", "pmid", "pubmed_id", "doi", "DOI", "reference"]),
            "pmid": find_first(d, ["PMID", "pmid", "pubmed_id"]),
            "doi": find_first(d, ["doi", "DOI"]),
            "query_name": find_first(d, ["query", "target_name", "Target Name"]),
            "source_url": source_url,
        }
        parsed_rows.append(base)
        if label is not None and math.isfinite(pactivity):
            labelled_rows.append(base)

    parsed = pd.DataFrame(parsed_rows)
    labelled = pd.DataFrame(labelled_rows)
    if not labelled.empty:
        labelled["label"] = labelled["label"].astype(int)
    return labelled, parsed


def fetch_json(url: str, timeout: int = 120) -> Any:
    req = Request(url, headers={"User-Agent": "flavonoid-ml-validation/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        data = resp.read().decode("utf-8", errors="replace")
    return json.loads(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="config/selected_target_uniprots.csv")
    ap.add_argument("--outdir", default="data/external_validation/bindingdb")
    ap.add_argument("--cutoff-nm", type=int, default=10000000,
                    help="Affinity cutoff in nM. Large values include weak binders for inactive labels.")
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    raw_dir = outdir / "raw_json"; raw_dir.mkdir(exist_ok=True)
    targets = pd.read_csv(args.targets)

    labelled_tables = []
    parsed_tables = []
    status_rows = []

    for _, row in targets.iterrows():
        target = row["target"]
        uniprot = row["uniprot_id"]
        params = {"uniprot": uniprot, "cutoff": args.cutoff_nm, "response": "application/json"}
        url = f"{BINDINGDB_API}?{urlencode(params)}"
        print(f"[BindingDB] {target} {uniprot}")
        try:
            raw = fetch_json(url)
            (raw_dir / f"{target}_{uniprot}.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
            labelled, parsed = extract_records(raw, target, uniprot, url)
            if not labelled.empty:
                labelled_tables.append(labelled)
            if not parsed.empty:
                parsed_tables.append(parsed)
            status_rows.append({
                "target": target,
                "uniprot_id": uniprot,
                "status": "ok",
                "parsed_records": len(parsed),
                "labelled_records": len(labelled),
                "url": url,
            })
        except Exception as e:
            status_rows.append({
                "target": target,
                "uniprot_id": uniprot,
                "status": f"failed: {type(e).__name__}: {e}",
                "parsed_records": 0,
                "labelled_records": 0,
                "url": url,
            })
        time.sleep(args.sleep)

    status = pd.DataFrame(status_rows)
    status.to_csv(outdir / "bindingdb_fetch_status.csv", index=False)

    labelled_cols = [
        "source","target","uniprot_id","compound_id","canonical_smiles","standard_type",
        "standard_value_raw","standard_value_nm","relation","pActivity","label","assay_id",
        "reference_id","pmid","doi","query_name","source_url"
    ]
    parsed_cols = labelled_cols

    labelled_all = pd.concat(labelled_tables, ignore_index=True) if labelled_tables else pd.DataFrame(columns=labelled_cols)
    parsed_all = pd.concat(parsed_tables, ignore_index=True) if parsed_tables else pd.DataFrame(columns=parsed_cols)

    labelled_all.to_csv(outdir / "bindingdb_external_activity_records_curated.csv", index=False)
    parsed_all.to_csv(outdir / "bindingdb_external_activity_records_parsed_all.csv", index=False)

    print(f"Wrote {outdir / 'bindingdb_external_activity_records_curated.csv'} ({len(labelled_all)} labelled rows)")
    print(f"Wrote {outdir / 'bindingdb_external_activity_records_parsed_all.csv'} ({len(parsed_all)} parsed rows)")


if __name__ == "__main__":
    main()
