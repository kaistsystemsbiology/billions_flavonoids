from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

# Compatibility handling for newer NumPy/PyTorch when running Chemprop 1.6.1.
try:
    if not hasattr(np, "VisibleDeprecationWarning") and hasattr(np, "exceptions"):
        np.VisibleDeprecationWarning = np.exceptions.VisibleDeprecationWarning
except Exception:
    pass

try:
    import torch
    _orig_torch_load = torch.load
    def _torch_load_compat(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)
    torch.load = _torch_load_compat
except Exception:
    pass

warnings.filterwarnings("ignore")

DEFAULT_TARGETS = [
    "EGFR", "ESR1", "AKT1", "AR", "DPP4", "PPARA",
    "AChE", "MAOB", "COX2", "HSP90AA1", "ADRB1",
]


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


def run_make_predictions(input_csv: Path, checkpoint: Path, preds_csv: Path, device: str = "cpu", batch_size: int = 256) -> pd.Series:
    try:
        from chemprop.args import PredictArgs
        from chemprop.train import make_predictions
    except Exception as e:
        raise RuntimeError(
            "Chemprop could not be imported. Activate the flavonoid-ai environment "
            "or install chemprop==1.6.1."
        ) from e

    argv = [
        "--test_path", str(input_csv),
        "--checkpoint_path", str(checkpoint),
        "--preds_path", str(preds_csv),
        "--batch_size", str(batch_size),
        "--num_workers", "0",
    ]
    if device == "cpu":
        argv.append("--no_cuda")
    args = PredictArgs().parse_args(argv)
    make_predictions(args=args)
    pred = pd.read_csv(preds_csv)
    score_col = [c for c in pred.columns if c != "smiles"][-1]
    return pred[score_col]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed/chembl_target_datasets")
    ap.add_argument("--models-dir", default="models/chemprop")
    ap.add_argument("--targets-file", default="config/manuscript_targets.txt")
    ap.add_argument("--outdir", default="results/generalisation_validation")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    targets = read_targets(args.targets_file)
    outdir = Path(args.outdir)
    tmpdir = outdir / "chemprop_test_prediction_tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for target in targets:
        print(f"[chemprop-test] {target}")
        test_path = Path(args.data_dir) / target / "test.csv"
        test = pd.read_csv(test_path).reset_index(drop=True)
        input_csv = tmpdir / f"{target}_test_smiles.csv"
        pd.DataFrame({"smiles": test["smiles"]}).to_csv(input_csv, index=False)

        out = pd.DataFrame({
            "target": target,
            "test_row_index": np.arange(len(test)),
            "smiles": test["smiles"].values,
            "label": test["label"].astype(int).values,
            "pActivity": test["pActivity"].values,
        })
        seed_cols = []
        for seed in range(3):
            checkpoint = Path(args.models_dir) / target / "fold_0" / f"model_{seed}" / "model.pt"
            pred_csv = tmpdir / f"{target}_seed{seed}_test_predictions.csv"
            if pred_csv.exists():
                pred = pd.read_csv(pred_csv)
                score_col = [c for c in pred.columns if c != "smiles"][-1]
                scores = pred[score_col]
            else:
                scores = run_make_predictions(input_csv, checkpoint, pred_csv, args.device, args.batch_size)
            col = f"seed{seed}_score"
            out[col] = scores.values
            seed_cols.append(col)
        out["mean_score"] = out[seed_cols].mean(axis=1)
        out["sd_score"] = out[seed_cols].std(axis=1)
        all_rows.append(out)

    merged = pd.concat(all_rows, ignore_index=True)
    out_path = outdir / "chemprop_test_predictions_11_targets.csv"
    merged.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
