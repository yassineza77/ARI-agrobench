"""ARI unchanged: equal family weighting. AC-mAP/RPD scenario-weighted."""
import json
import numpy as np
import pandas as pd
from benchmark_protocol import canonical, scenario_grid, MODELS


def summarize(df, strict_grid=True):
    df=df.copy()
    if 'training_seed' in df and df.training_seed.nunique()!=1:
        raise ValueError('Use one training seed per summary, not pooled checkpoints')
    if not np.isfinite(df.mAP50).all() or not df.mAP50.between(0,1).all():
        raise ValueError('Invalid AP50')
    df['_key']=[canonical([f,json.loads(p),int(s)]) for f,p,s in zip(df.family,df.raw_params,df.seed)]
    if df.duplicated(['model','_key']).any(): raise ValueError('Duplicate detector/scenario rows')
    expected={canonical([s['family'],s['params'],s['seed']]) for s in scenario_grid()}
    models=list(df.model.unique())
    if strict_grid and set(models)!=set(MODELS): raise ValueError('Missing model')
    first=set(df[df.model==models[0]]._key)
    if strict_grid and first!=expected: raise ValueError('Incomplete or unexpected scenario grid')
    for m in models:
        if set(df[df.model==m]._key)!=first: raise ValueError(f'Scenario mismatch: {m}')
    if 'dataset_hash' in df and (df.groupby('_key').dataset_hash.nunique()!=1).any():
        raise ValueError('Different dataset hashes across detectors for same condition')
    clean=df[df.family=='clean']
    if len(clean)!=len(models) or clean.model.nunique()!=len(models): raise ValueError('Need exactly one clean baseline per model')
    clean=clean.set_index('model')
    if (clean.mAP50<=0).any(): raise ValueError('ARI and RPD undefined when clean AP50 <= 0')
    corr=df[df.family!='clean'].copy()
    if corr.empty: raise ValueError('No corruptions')
    corr['mAP_Clean']=corr.model.map(clean.mAP50)
    corr['Retention']=corr.mAP50/corr.mAP_Clean
    family=corr.groupby(['model','family']).agg(ARI=('Retention','mean'),mean_AP50=('mAP50','mean')).reset_index()
    family=family.rename(columns={'model':'Model','family':'Family'})
    base=family[family.Model=='yolov8n'].set_index('Family').mean_AP50
    rows=[]
    for m in models:
        fc=family[family.Model==m].set_index('Family')
        mc=float(clean.loc[m,'mAP50']); ac=float(corr[corr.model==m].mAP50.mean())
        denom=1-base.reindex(fc.index)
        mce=float('nan') if denom.isna().any() or (denom<=1e-12).any() else float(100*((1-fc.mean_AP50)/denom).mean())
        rows.append({'Model':m,'ARI':float(fc.ARI.mean()),'mAP_clean':mc,
                     'mAP5095_clean':float(clean.loc[m,'mAP5095']) if 'mAP5095' in clean else float('nan'),
                     'Avg Corrupted mAP':ac,'Relative Drop (%)':100*(1-ac/mc),'mCE':mce})
    return pd.DataFrame(rows),family,corr.drop(columns='_key')
