#!/usr/bin/env python3
"""Cross-seed family profiles and latency/ARI comparison from validated runs."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from validate_protocol import load_runs
from agrobench_metrics import summarize
from plot_severity_trajectories import PARAMETERS


def main():
    p=argparse.ArgumentParser(); p.add_argument('--runs',nargs='+',type=Path,required=True); p.add_argument('--latency',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); runs=load_runs(a.runs)
    lm=json.loads((a.latency/'latency_metadata.json').read_text()); lat=pd.read_csv(a.latency/'latency_samples.csv')
    if lm['pilot'] or lm['dataset_sha256']!=runs[0][0]['dataset_sha256']: raise ValueError('Latency dataset mismatch or pilot')
    corr=[]; metrics=[]
    for meta,df in runs:
        seed=meta['training_seed']; ov,_,cr=summarize(df); ov['training_seed']=seed; metrics.append(ov)
        for model,ck in meta['checkpoints'].items():
            sub=lat[(lat.model==model)&(lat.training_seed==seed)]
            if len(sub)!=173*lm['repeats'] or set(sub.checkpoint_sha256)!={ck['sha256']} or sub.duplicated(['repeat','image_id']).any() or (sub.groupby('repeat').image_id.nunique()!=173).any(): raise ValueError('Latency checkpoint or sample mismatch')
        params=pd.DataFrame([json.loads(x) for x in cr.raw_params],index=cr.index); corr.append(pd.concat([cr,params],axis=1))
    a.out.mkdir(parents=True,exist_ok=False); df=pd.concat(corr,ignore_index=True)
    for family,(x,stratum,reverse) in PARAMETERS.items():
        sub=df[df.family==family]; keys=['model',x]+([stratum] if stratum else [])
        # Average nuisance modulation settings first, then calculate between-seed SD.
        per=sub.groupby(keys+['training_seed']).Retention.mean().reset_index(); agg=per.groupby(keys).Retention.agg(['mean','std','count']).reset_index()
        agg.to_csv(a.out/f'{family}_seed_profile.csv',index=False); fig,ax=plt.subplots(figsize=(8,5))
        for name,g in agg.groupby(['model',stratum] if stratum else 'model'):
            g=g.sort_values(x); ax.errorbar(g[x],g['mean'],yerr=g['std'],marker='o',label=str(name))
        if reverse: ax.invert_xaxis()
        ax.set(xlabel=x,ylabel='AP50 retention (mean ± seed SD)',title=family); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(a.out/f'{family}.pdf'); plt.close(fig)
    c=df[df.family=='colorcast'].copy(); c['configuration']=c.apply(lambda r:f'({r.r:g}, {r.g:g}, {r.b:g})',axis=1)
    g=c.groupby(['model','configuration','training_seed']).Retention.mean().groupby(level=[0,1]).agg(['mean','std']).reset_index(); g.to_csv(a.out/'colorcast_seed_profile.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,5)); g.pivot(index='configuration',columns='model',values='mean').plot.bar(yerr=g.pivot(index='configuration',columns='model',values='std'),ax=ax); ax.set(ylabel='AP50 retention (mean ± seed SD)',xlabel='RGB multipliers'); fig.tight_layout(); fig.savefig(a.out/'colorcast.pdf'); plt.close(fig)
    # Pareto uses mean serial end-to-end latency and mean ARI only; no statistical dominance claim.
    ov=pd.concat(metrics); l=lat.groupby(['model','training_seed']).latency_ms.mean().reset_index().rename(columns={'model':'Model'}); both=ov.merge(l,on=['Model','training_seed'],validate='one_to_one'); agg=both.groupby('Model')[['ARI','Avg Corrupted mAP','mAP_clean','latency_ms']].agg(['mean','std']); agg.columns=['_'.join(c) for c in agg.columns]; agg=agg.reset_index()
    agg['pareto_nondominated']=[not any((agg.latency_ms_mean<=r.latency_ms_mean)&(agg.ARI_mean>=r.ARI_mean)&((agg.latency_ms_mean<r.latency_ms_mean)|(agg.ARI_mean>r.ARI_mean))) for r in agg.itertuples()]; agg.to_csv(a.out/'pareto.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,5));
    for r in agg.itertuples():
        ax.errorbar(r.latency_ms_mean,r.ARI_mean,xerr=r.latency_ms_std,yerr=r.ARI_std,fmt='o'); ax.annotate(r.Model,(r.latency_ms_mean,r.ARI_mean),xytext=(5,5),textcoords='offset points')
    ax.set(xlabel='Serial end-to-end latency (ms/image)',ylabel='ARI (mean ± seed SD)'); fig.tight_layout(); fig.savefig(a.out/'pareto.pdf'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for _,r in agg.iterrows():
        ax.errorbar(r.latency_ms_mean,r['Avg Corrupted mAP_mean'],xerr=r.latency_ms_std,yerr=r['Avg Corrupted mAP_std'],fmt='o'); ax.annotate(r.Model,(r.latency_ms_mean,r['Avg Corrupted mAP_mean']),xytext=(5,5),textcoords='offset points')
    ax.set(xlabel='Serial end-to-end latency (ms/image)',ylabel='AC-mAP (mean ± seed SD)'); fig.tight_layout(); fig.savefig(a.out/'absolute_accuracy_latency.pdf'); plt.close(fig)
if __name__=='__main__': main()
