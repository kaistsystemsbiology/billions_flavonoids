import argparse
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

TARGETS = ['EGFR','ESR1','AKT1','AR','DPP4','PPARA','AChE','MAOB','COX2','HSP90AA1','ADRB1']

def fp(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None: return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--flavonoids', default='data/inference/flavonoid_library_1146_smiles.csv')
    p.add_argument('--data-dir', default='data/processed/chembl_target_datasets')
    p.add_argument('--output', default='results/model_evaluation/applicability_domain_11_targets.csv')
    args=p.parse_args()
    flav=pd.read_csv(args.flavonoids)
    flav_fps=[fp(s) for s in flav['canonical_smiles']]
    rows=[]
    for target in TARGETS:
        tr=pd.read_csv(Path(args.data_dir)/target/'train.csv')
        tr_fps=[fp(s) for s in tr['smiles']]
        train_smiles=tr['smiles'].tolist()
        for idx, f in enumerate(flav_fps):
            sims=DataStructs.BulkTanimotoSimilarity(f, tr_fps) if f is not None else []
            if sims:
                j=int(np.argmax(sims)); max_sim=float(sims[j]); nn=train_smiles[j]
            else:
                max_sim=np.nan; nn=''
            rows.append({'target_name':target,'compound_id':flav.loc[idx,'compound_id'],'compound_name':flav.loc[idx,'compound_name'],'max_tanimoto_to_train':max_sim,'nearest_train_smiles':nn})
    out=Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out,index=False)
    print(f'Wrote {out}')
if __name__=='__main__': main()
