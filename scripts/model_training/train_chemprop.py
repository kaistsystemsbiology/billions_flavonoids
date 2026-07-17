import argparse, subprocess
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--target', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--data-dir', default='data/processed/chembl_target_datasets')
    p.add_argument('--outdir', default='results/retrained_models')
    args=p.parse_args()
    train=Path(args.data_dir)/args.target/'train.csv'
    save=Path(args.outdir)/args.target/f'seed_{args.seed}'
    save.mkdir(parents=True, exist_ok=True)
    cmd=[
        'chemprop_train', '--data_path', str(train), '--dataset_type', 'classification',
        '--save_dir', str(save), '--smiles_columns', 'smiles', '--target_columns', 'label',
        '--epochs', '50', '--batch_size', '50', '--hidden_size', '300', '--depth', '3',
        '--ffn_num_layers', '2', '--seed', str(args.seed), '--split_type', 'scaffold_balanced'
    ]
    if args.device == 'cpu':
        cmd += ['--no_cuda']
    print(' '.join(cmd))
    subprocess.run(cmd, check=True)
if __name__ == '__main__': main()
