#!/usr/bin/env python3
"""Plot physically meaningful parameter response, not pooled ordinal severity/AURC."""
import argparse,json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from agrobench_metrics import summarize
from validate_protocol import load_run

PARAMETERS={'lowpass':('cutoff',None,True),'downup':('scale',None,True),'motion':('ksize','angle',False),
 'fog':('beta','A',False),'jpeg':('quality',None,True),'cutout':('boxes','max_frac',False),
 'vignette':('strength',None,False),'posterize':('bits',None,True)}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run-dir',type=Path,required=True); a=ap.parse_args()
    _,_,corr=summarize(load_run(a.run_dir)[1])
    params=pd.DataFrame([json.loads(p) for p in corr.raw_params],index=corr.index)
    corr=pd.concat([corr,params],axis=1)
    out=a.run_dir/'parameter_profiles'; out.mkdir(exist_ok=True)
    tables=[]
    for family,(x,stratum,reverse) in PARAMETERS.items():
        sub=corr[corr.family==family]; keys=['model',x]+([stratum] if stratum else [])
        agg=sub.groupby(keys).Retention.agg(['mean','std','count']).reset_index(); agg['family']=family
        agg.to_csv(out/f'{family}.csv',index=False); tables.append(agg)
        fig,ax=plt.subplots(figsize=(8,5))
        groups=agg.groupby(['model',stratum] if stratum else 'model')
        for name,g in groups:
            g=g.sort_values(x); ax.errorbar(g[x],g['mean'],yerr=g['std'].fillna(0),marker='o',label=str(name))
        if reverse: ax.invert_xaxis()
        ax.set(xlabel=x,ylabel='Mean AP50 retention',title=f'{family}: parameter response')
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out/f'{family}.png',dpi=200); plt.close(fig)
    sub=corr[corr.family=='colorcast'].copy()
    sub['configuration']=sub.apply(lambda r:f"({r.r:g}, {r.g:g}, {r.b:g})",axis=1)
    agg=sub.groupby(['configuration','model']).Retention.agg(['mean','std','count']).reset_index(); agg.to_csv(out/'colorcast.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,5)); agg.pivot(index='configuration',columns='model',values='mean').plot.bar(ax=ax)
    ax.set(xlabel='RGB multipliers (categorical)',ylabel='Mean AP50 retention'); fig.tight_layout(); fig.savefig(out/'colorcast.png',dpi=200); plt.close(fig)
    print('SD describes spread across global modulation settings; not a confidence interval.')
if __name__=='__main__': main()
