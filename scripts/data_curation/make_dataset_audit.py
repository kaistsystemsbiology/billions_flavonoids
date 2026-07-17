import argparse
from pathlib import Path
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', default='data/processed/chembl_target_datasets')
    p.add_argument('--targets', default='config/manuscript_targets.csv')
    p.add_argument('--output', default='results/curation_check/dataset_audit_11targets.csv')
    args = p.parse_args()
    targets = pd.read_csv(args.targets)
    rows=[]
    base=Path(args.datasets)
    for target in targets['target_name']:
        all_df = pd.read_csv(base/target/'all_data.csv')
        tr = pd.read_csv(base/target/'train.csv')
        va = pd.read_csv(base/target/'val.csv')
        te = pd.read_csv(base/target/'test.csv')
        rows.append({
            'target_name': target,
            'target_chembl_id': targets.set_index('target_name').loc[target,'chembl_id'],
            'total_compounds': len(all_df),
            'active_compounds': int(all_df['label'].sum()),
            'inactive_compounds': int((1-all_df['label']).sum()),
            'positive_prevalence_all': all_df['label'].mean(),
            'n_train': len(tr), 'n_val': len(va), 'n_test': len(te),
            'n_test_positive': int(te['label'].sum()),
            'n_test_negative': int((1-te['label']).sum()),
            'pr_auc_baseline_test': te['label'].mean()
        })
    out=Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'Wrote {out}')
if __name__ == '__main__': main()
