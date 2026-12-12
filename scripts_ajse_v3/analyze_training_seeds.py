#!/usr/bin/env python3
import argparse,itertools,json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import kendalltau,rankdata
from validate_protocol import load_runs
from agrobench_metrics import summarize


def exact_tau(x,y):
    t=float(kendalltau(x,y).statistic)
    if not np.isfinite(t): return t,np.nan
    vals=[float(kendalltau(x,p).statistic) for p in itertools.permutations(y)]
    return t,sum(abs(v)>=abs(t)-1e-12 for v in vals)/len(vals)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--runs',nargs='+',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); results=load_runs(a.runs); a.out.mkdir(parents=True,exist_ok=False)
    allrows=[]; famrows=[]; ranks=[]; taus=[]; configs=[]
    for meta,df in results:
        seed=meta['training_seed']; overall,fam,corr=summarize(df); overall['training_seed']=seed; fam['training_seed']=seed
        allrows.append(overall); famrows.append(fam)
        c=corr.groupby(['model','family','severity']).Retention.agg(retention_mean='mean',modulation_sd='std',n_modulations='size').reset_index()
        c['training_seed']=seed; configs.append(c)
        t,pv=exact_tau(overall.mAP_clean.to_numpy(),overall.ARI.to_numpy()); taus.append(dict(training_seed=seed,tau=t,exact_two_sided_p=pv))
        r=overall[['Model','training_seed']].copy(); r['clean_rank']=rankdata(-overall.mAP_clean,method='average'); r['ari_rank']=rankdata(-overall.ARI,method='average'); ranks.append(r)
    df=pd.concat(allrows,ignore_index=True); df.to_csv(a.out/'metrics_per_seed.csv',index=False)
    cols=['ARI','mAP_clean','mAP5095_clean','Avg Corrupted mAP','Relative Drop (%)','mCE']; agg=df.groupby('Model')[cols].agg(['mean','std','count']); agg.columns=['_'.join(c) for c in agg.columns]; agg.to_csv(a.out/'metrics_mean_sd.csv')
    fam=pd.concat(famrows); fam.to_csv(a.out/'family_per_seed.csv',index=False); fam.groupby(['Model','Family'])[['ARI','mean_AP50']].agg(['mean','std']).to_csv(a.out/'family_mean_sd.csv')
    cfg=pd.concat(configs,ignore_index=True); cfg.to_csv(a.out/'configuration_per_seed.csv',index=False)
    cm=cfg.groupby(['model','family','severity']).agg(retention_mean=('retention_mean','mean'),seed_sd=('retention_mean','std'),mean_within_seed_modulation_sd=('modulation_sd','mean')).reset_index()
    cm.to_csv(a.out/'configuration_variability.csv',index=False)
    cm.groupby(['model','family']).retention_mean.agg(across_configuration_sd='std',min_retention='min',max_retention='max',n_configurations='size').to_csv(a.out/'family_configuration_variability.csv')
    r=pd.concat(ranks); r.to_csv(a.out/'ranks_per_seed.csv',index=False); r.groupby('Model')[['clean_rank','ari_rank']].agg(['mean','std','min','max']).to_csv(a.out/'rank_stability.csv')
    for k in ['clean_rank','ari_rank']: pd.crosstab(r.Model,r[k]).to_csv(a.out/f'{k}_frequencies.csv')
    avg=df.groupby('Model')[cols].mean(); t,pv=exact_tau(avg.mAP_clean.to_numpy(),avg.ARI.to_numpy()); taus.append(dict(training_seed='mean_metrics',tau=t,exact_two_sided_p=pv)); pd.DataFrame(taus).to_csv(a.out/'kendall.csv',index=False)
    print(agg.to_string()); print('SD is across three training repetitions; Kendall p is descriptive, not generalization to other detectors.')
if __name__=='__main__': main()
