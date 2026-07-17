import argparse, subprocess
from pathlib import Path
import pandas as pd

TARGETS = ['EGFR','ESR1','AKT1','AR','DPP4','PPARA','AChE','MAOB','COX2','HSP90AA1','ADRB1']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input', default='data/inference/flavonoid_library_1146_smiles.csv')
    p.add_argument('--models', default='models/chemprop')
    p.add_argument('--outdir', default='results/model_predictions')
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args=p.parse_args()
    outdir=Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    # Chemprop expects a smiles column. Make a temporary input with smiles only.
    flav = pd.read_csv(args.input)
    pred_input = outdir/'flavonoids_1146_for_chemprop.csv'
    pd.DataFrame({'smiles': flav['canonical_smiles']}).to_csv(pred_input, index=False)
    merged = flav[['compound_id','compound_name','canonical_smiles']].copy()
    for target in TARGETS:
        target_cols=[]
        for seed in range(3):
            ckpt = Path(args.models)/target/'fold_0'/f'model_{seed}'/'model.pt'
            pred_out = outdir/f'{target}_seed{seed}_predictions.csv'
            cmd=['chemprop_predict','--test_path',str(pred_input),'--checkpoint_path',str(ckpt),'--preds_path',str(pred_out)]
            if args.device=='cpu': cmd += ['--no_cuda']
            subprocess.run(cmd, check=True)
            pred = pd.read_csv(pred_out)
            score_col = [c for c in pred.columns if c != 'smiles'][-1]
            merged[f'{target}_seed{seed}'] = pred[score_col].values
            target_cols.append(f'{target}_seed{seed}')
        merged[f'{target}_mean_score'] = merged[target_cols].mean(axis=1)
        merged[f'{target}_sd_score'] = merged[target_cols].std(axis=1)
    merged.to_csv(outdir/'flavonoid_library_1146_seedwise_predictions.csv', index=False)
    print(f'Wrote {outdir/"flavonoid_library_1146_seedwise_predictions.csv"}')
if __name__ == '__main__': main()
