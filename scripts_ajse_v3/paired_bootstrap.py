#!/usr/bin/env python3
"""Paired test-image bootstrap of single-class COCO AP50, ARI and RPD.
No crowd, ignore, area restrictions: matches frozen YOLO targets. The AP50
implementation is checked against every stored common-evaluator AP50 before use.
Resampling is conditional on the fixed checkpoints, not new training runs.
"""
import argparse,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark_protocol import MODELS,TRAIN_SEEDS,FAMILY_GRIDS,AP_MAX_DETECTIONS
from validate_protocol import load_runs


def iou(a,b):
    inter=np.maximum(0,np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2])).prod(axis=1)
    return inter/((a[2:]-a[:2]).prod()+(b[:,2:]-b[:,:2]).prod(axis=1)-inter)


def prepare(records,ids):
    by={r['image_id']:r for r in records}
    if len(by)!=len(records) or set(by)!=set(ids): raise ValueError('Prediction image inventory mismatch')
    gs=[]; ss=[]; ts=[]; ii=[]; rr=[]
    for j,key in enumerate(ids):
        r=by[key]; p=r['prediction']; g=r['target']; gt=np.asarray(g['boxes'],dtype=float).reshape(-1,4); boxes=np.asarray(p['boxes'],dtype=float).reshape(-1,4); scores=np.asarray(p['scores'],dtype=float)
        if len(scores)!=len(boxes) or len(g['labels'])!=len(gt) or len(p['labels'])!=len(boxes) or any(c!=0 for c in g['labels']+p['labels']): raise ValueError('Invalid prediction schema/class')
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all() or not np.isfinite(gt).all() or ((gt[:,2:]<=gt[:,:2]).any()) or ((boxes[:,2:]<=boxes[:,:2]).any()): raise ValueError('Invalid coordinates')
        order=np.argsort(-scores,kind='stable')[:AP_MAX_DETECTIONS]; gs.append(len(gt)); used=np.zeros(len(gt),bool)
        for k,idx in enumerate(order):
            v=iou(boxes[idx],gt); v[used]=-1
            # COCO matching replaces on equal IoU, i.e. last unmatched maximum.
            hit=False
            if len(v) and v.max()>=.5:
                hit=True; used[np.flatnonzero(v==v.max())[-1]]=True
            ss.append(scores[idx]); ts.append(hit); ii.append(j); rr.append(k)
    # COCO stable sort by descending score; equal scores preserve image order and local rank.
    order=np.argsort(-np.asarray(ss),kind='stable')
    return np.asarray(gs),np.asarray(ss)[order],np.asarray(ts,dtype=bool)[order],np.asarray(ii,dtype=int)[order],np.asarray(rr,dtype=int)[order]


def ap_from_flags(tp,n_gt):
    if n_gt<=0: return np.nan
    if not len(tp): return 0.
    t=np.cumsum(tp,dtype=np.float64); recall=t/n_gt; precision=t/np.arange(1,len(t)+1)
    precision=np.maximum.accumulate(precision[::-1])[::-1]; loc=np.searchsorted(recall,np.linspace(0,1,101),side='left'); good=loc<len(t)
    return float(precision[loc[good]].sum()/101)


def sample_ap(prep,counts):
    gs,ss,ts,ii,rr=prep; n_gt=int(gs@counts)
    # Replicas are ordered by original image index, then copy index. Re-sort
    # equal-score detections so repeated images behave as distinct COCO images.
    repeats=counts[ii]; total=int(repeats.sum())
    if not total: return 0. if n_gt else np.nan
    ix=np.repeat(np.arange(len(ii)),repeats); start=np.repeat(np.cumsum(repeats)-repeats,repeats); copy=np.arange(total)-start
    if len(ss)>1 and np.any(ss[1:]==ss[:-1]):
        order=np.lexsort((rr[ix],copy,ii[ix],-ss[ix])); ix=ix[order]
    return ap_from_flags(ts[ix],n_gt)


def target_signature(records):
    return {r['image_id']:r['target'] for r in records}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--runs',nargs='+',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--resamples',type=int,default=1000); p.add_argument('--seed',type=int,default=91827); a=p.parse_args()
    if a.resamples<2: p.error('At least two resamples required')
    runs=load_runs(a.runs); a.out.mkdir(parents=True,exist_ok=False); B=a.resamples
    first=pd.read_csv(a.runs[0]/'master_results.csv').iloc[0]; records=json.loads((a.runs[0]/first.prediction_file).read_text()); ids=sorted(r['image_id'] for r in records); gt=target_signature(records)
    n=len(ids)
    if n!=173 or len(set(ids))!=n: raise ValueError('Expected 173 unique test image IDs')
    rng=np.random.default_rng(a.seed); counts=rng.multinomial(n,np.full(n,1/n),size=B); np.save(a.out/'resample_counts.npy',counts); (a.out/'image_ids.json').write_text(json.dumps(ids))
    all_metrics={}; details=[]
    for run,(meta,df) in zip(a.runs,runs):
        seed=meta['training_seed']
        for model in MODELS:
            sub=df[df.model==model]; clean=None; fam={f:np.zeros(B) for f in FAMILY_GRIDS}; sizes={f:0 for f in fam}
            for j,r in enumerate(sub.itertuples(),1):
                records=json.loads((run/r.prediction_file).read_text())
                if target_signature(records)!=gt: raise ValueError(f'Targets changed: {r.prediction_file}')
                prep=prepare(records,ids); baseline=sample_ap(prep,np.ones(n,dtype=int))
                if abs(baseline-r.mAP50)>2e-6: raise ValueError(f'AP50 parity failed: {r.prediction_file}: {baseline} vs {r.mAP50}')
                v=np.array([sample_ap(prep,c) for c in counts]);
                if r.family=='clean': clean=v
                else: fam[r.family]+=v; sizes[r.family]+=1
                if j%50==0: print(f'{seed} {model}: {j}/{len(sub)}',flush=True)
            ac=sum(fam.values())/sum(sizes.values()); valid=clean>0
            ari=np.divide(np.mean([fam[f]/sizes[f] for f in fam],axis=0),clean,out=np.full(B,np.nan),where=valid)
            rpd=100*(1-np.divide(ac,clean,out=np.full(B,np.nan),where=valid))
            all_metrics[(seed,model)]=dict(clean_AP50=clean,AC_mAP=ac,ARI=ari,RPD=rpd)
            np.savez_compressed(a.out/f'bootstrap_{seed}_{model}.npz',**all_metrics[(seed,model)])
    # All resamples must be shared. Undefined ratios are excluded and reported.
    def report(scope,model,metric,v):
        finite=v[np.isfinite(v)]; lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
        details.append(dict(scope=scope,model=model,metric=metric,lower95=lo,upper95=hi,valid_resamples=len(finite),requested=B))
    for (seed,model),metrics in all_metrics.items():
        for k,v in metrics.items(): report(str(seed),model,k,v)
    avg={m:{k:np.mean([all_metrics[s,m][k] for s in TRAIN_SEEDS],axis=0) for k in all_metrics[TRAIN_SEEDS[0],m]} for m in MODELS}
    for m,metrics in avg.items():
        for k,v in metrics.items(): report('mean_fixed_checkpoints',m,k,v)
    for m1,m2 in itertools.combinations(MODELS,2): report('paired_mean_fixed_checkpoints',m1+' minus '+m2,'ARI',avg[m1]['ARI']-avg[m2]['ARI'])
    pd.DataFrame(details).to_csv(a.out/'bootstrap_intervals.csv',index=False)
    (a.out/'bootstrap_metadata.json').write_text(json.dumps(dict(seed=a.seed,resamples=B,unit='original test image ID',conditional_on='fixed trained checkpoints and fixed corruption grid',interval='percentile 95%',pairwise='unadjusted descriptive intervals',tie_order='original image ID then replica index then stable local detection rank'),indent=2))
if __name__=='__main__': main()
