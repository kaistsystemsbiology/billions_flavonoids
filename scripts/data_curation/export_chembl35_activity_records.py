import argparse
import pandas as pd

TARGETS = {
    'EGFR': 'CHEMBL203', 'ESR1': 'CHEMBL206', 'AKT1': 'CHEMBL4282',
    'AR': 'CHEMBL1871', 'DPP4': 'CHEMBL284', 'PPARA': 'CHEMBL239',
    'AChE': 'CHEMBL220', 'MAOB': 'CHEMBL2039', 'COX2': 'CHEMBL230',
    'HSP90AA1': 'CHEMBL3880', 'ADRB1': 'CHEMBL213'
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data/raw/chembl/chembl35_11target_full_activity_records.csv')
    args = parser.parse_args()
    try:
        from chembl_webresource_client.new_client import new_client
    except ImportError as e:
        raise SystemExit('Install chembl_webresource_client before running this script.') from e

    rows = []
    activity = new_client.activity
    for target_name, target_id in TARGETS.items():
        records = activity.filter(target_chembl_id=target_id).only([
            'activity_id','assay_chembl_id','assay_type','document_chembl_id',
            'molecule_chembl_id','canonical_smiles','standard_type','standard_relation',
            'standard_value','standard_units','pchembl_value','target_chembl_id'
        ])
        for r in records:
            r = dict(r)
            r['target_name'] = target_name
            rows.append(r)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f'Wrote {len(rows)} records to {args.output}')

if __name__ == '__main__':
    main()
