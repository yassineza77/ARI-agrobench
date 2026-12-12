#!/usr/bin/env python3
"""Descriptive deployment decision table, not measured edge performance."""
import argparse,json
from pathlib import Path
import pandas as pd
from validate_protocol import load_runs
from agrobench_metrics import summarize

def main():
    p=argparse.ArgumentParser(); p.add_argument('--runs',nargs='+',type=Path,required=True); p.add_argument('--latency',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--min-ac-map',type=float,default=0.); p.add_argument('--max-ms',type=float,default=float('inf')); a=p.parse_args()
    runs=load_runs(a.runs); lat=pd.read_csv(a.latency/'latency_samples.csv'); lm=json.loads((a.latency/'latency_metadata.json').read_text())
    if lm['pilot'] or lm['dataset_sha256']!=runs[0][0]['dataset_sha256']: raise ValueError('Latency split mismatch')
    rows=[]; families=[]
    for meta,df in runs:
        ov,fam,_=summarize(df); seed=meta['training_seed']; fam['training_seed']=seed; families.append(fam)
        for r in ov.to_dict('records'):
            m=r['Model']; sub=lat[(lat.model==m)&(lat.training_seed==seed)]
            if len(sub)!=173*lm['repeats'] or set(sub.checkpoint_sha256)!={meta['checkpoints'][m]['sha256']} or sub.duplicated(['repeat','image_id']).any() or (sub.groupby('repeat').image_id.nunique()!=173).any(): raise ValueError('Latency inventory mismatch')
            rows.append({**r,'training_seed':seed,'latency_ms':sub.latency_ms.mean(),**meta['model_complexity'][m]})
    cols=['mAP_clean','mAP5095_clean','Avg Corrupted mAP','ARI','latency_ms','parameter_memory_fp32_mib','n_parameters']
    table=pd.DataFrame(rows).groupby('Model')[cols].mean().reset_index(); table['eligible']=(table['Avg Corrupted mAP']>=a.min_ac_map)&(table.latency_ms<=a.max_ms)
    table['pareto_ac_latency']=[not ((table.latency_ms<=r['latency_ms'])&(table['Avg Corrupted mAP']>=r['Avg Corrupted mAP'])&((table.latency_ms<r['latency_ms'])|(table['Avg Corrupted mAP']>r['Avg Corrupted mAP']))).any() for _,r in table.iterrows()]
    a.out.mkdir(parents=True,exist_ok=False); table.to_csv(a.out/'selection_table.csv',index=False)
    fam=pd.concat(families).groupby(['Family','Model'])[['ARI','mean_AP50']].mean().reset_index(); fam.sort_values(['Family','mean_AP50'],ascending=[True,False]).to_csv(a.out/'family_selection.csv',index=False)
    eligible=table[table.eligible].sort_values(['Avg Corrupted mAP','latency_ms'],ascending=[False,True]); (a.out/'decision.txt').write_text('Highest mean corrupted AP50 among eligible detectors (ties favor lower latency): '+(eligible.iloc[0].Model if len(eligible) else 'None')+'\nDescriptive fixed-grid comparison on measured desktop GPU; no edge-device claim.\n')
if __name__=='__main__': main()
