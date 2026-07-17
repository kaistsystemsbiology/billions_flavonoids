import argparse
from pathlib import Path
import pandas as pd
TARGETS=['EGFR','ESR1','AKT1','AR','DPP4','PPARA','AChE','MAOB','COX2','HSP90AA1','ADRB1']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--predictions', default='results/model_predictions/flavonoid_library_1146_seedwise_predictions.csv')
    p.add_argument('--ad', default='results/model_evaluation/applicability_domain_11_targets.csv')
    p.add_argument('--output', default='results/model_predictions/flavonoid_library_1146_prioritisation_table.csv')
    args=p.parse_args()
    pred=pd.read_csv(args.predictions)
    ad=pd.read_csv(args.ad)
    rows=[]
    for target in TARGETS:
        mean_col=f'{target}_mean_score'; sd_col=f'{target}_sd_score'
        temp=pred[['compound_id','compound_name','canonical_smiles',mean_col,sd_col]].copy()
        temp=temp.rename(columns={mean_col:'mean_score', sd_col:'sd_score'})
        temp['target_name']=target
        temp['rank']=temp['mean_score'].rank(ascending=False, method='min').astype(int)
        temp['percentile']=1-(temp['rank']-1)/(len(temp)-1)
        rows.append(temp)
    outdf=pd.concat(rows, ignore_index=True)
    outdf=outdf.merge(ad[['target_name','compound_id','max_tanimoto_to_train','nearest_train_smiles']], on=['target_name','compound_id'], how='left')
    out=Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    outdf.to_csv(out,index=False)
    print(f'Wrote {out}')
if __name__=='__main__': main()
