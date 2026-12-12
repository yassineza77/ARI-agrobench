#!/usr/bin/env python3
"""Reproduce selected failure cases from a completed run, at a fixed confidence/IoU."""
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from benchmark_protocol import *
from validate_protocol import load_run,validate_dataset
from provenance import hashes,EVAL_FILES
from generate_corruption_examples import regenerate

def match(record):
    gt=np.array(record['target']['boxes'],float).reshape(-1,4); pred=record['prediction']; boxes=np.array(pred['boxes'],float).reshape(-1,4); scores=np.array(pred['scores']); keep=np.flatnonzero(scores>=VISUAL_THRESH); keep=keep[np.argsort(-scores[keep],kind='stable')]; used=set(); hits=[]; fp=[]
    for i in keep:
        b=boxes[i]; inter=np.maximum(0,np.minimum(b[2:],gt[:,2:])-np.maximum(b[:2],gt[:,:2])).prod(axis=1); union=(b[2:]-b[:2]).prod()+(gt[:,2:]-gt[:,:2]).prod(axis=1)-inter
        ious=inter/union; candidates=[j for j in range(len(gt)) if j not in used]
        j=max(candidates,key=lambda j:ious[j]) if candidates else None
        if j is not None and ious[j]>=.5: used.add(j); hits.append(int(i))
        else: fp.append(int(i))
    return dict(tp=len(hits),fp=len(fp),fn=len(gt)-len(used),hit_indices=hits,fp_indices=fp)

def read_rows(run,df):
    return {r.model:{v['image_id']:v for v in json.loads((run/r.prediction_file).read_text())} for r in df.itertuples()}

def panel(ax,path,rec,title):
    with Image.open(path) as im: ax.imshow(im.convert('RGB'))
    for b in rec['target']['boxes']: ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor='lime',linewidth=1.4,linestyle='--'))
    stats=match(rec); pred=rec['prediction']
    for i in stats['hit_indices']+stats['fp_indices']:
        b=pred['boxes'][i]; color='cyan' if i in stats['hit_indices'] else 'red'; ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor=color,linewidth=.8)); ax.text(b[0],b[1],f'{pred["scores"][i]:.2f}',color=color,fontsize=5)
    ax.set_title(f'{title}\nTP={stats["tp"]}, FP={stats["fp"]}, FN={stats["fn"]}',fontsize=9); ax.axis('off')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--smoke',action='store_true'); a=p.parse_args(); meta,df=load_run(a.run,a.smoke); verified=validate_dataset()
    if verified!=meta['verified_partition_hashes'] or hashes(EVAL_FILES)!=meta['source_hashes']: raise ValueError('Cannot exactly regenerate: source or dataset differs')
    split=meta['split']; images=DATASET/split/'images'; labels=DATASET/split/'labels'; paths={p.stem:p for p in image_paths(images)}; clean=read_rows(a.run,df[df.family=='clean']); baseline={(m,i):match(r) for m,records in clean.items() for i,r in records.items()}; a.out.mkdir(parents=True,exist_ok=False); manifest=[]
    # Predefined illustrative selection: maximize increase in missed targets across models,
    # then increase in false positives; stable scenario/ID tie break. Not prevalence evidence.
    for family in FAMILY_GRIDS:
        best=None; selected=None
        for sid,sub in df[df.family==family].groupby('corruption_id',sort=True):
            records=read_rows(a.run,sub)
            for i in sorted(paths):
                stats={m:match(records[m][i]) for m in MODELS}; fn=sum(stats[m]['fn']-baseline[m,i]['fn'] for m in MODELS); fp=sum(stats[m]['fp']-baseline[m,i]['fp'] for m in MODELS); disagreement=max(v['tp'] for v in stats.values())-min(v['tp'] for v in stats.values()); key=(fn,fp,disagreement)
                if best is None or key>best: best=key; selected=(sid,i,{m:records[m][i] for m in MODELS},stats)
        sid,i,records,stats=selected; scenario=next(s for s in meta['scenarios'] if s['corruption_id']==sid)
        with tempfile.TemporaryDirectory() as t:
            im,lb=regenerate(images,labels,scenario,Path(t))
            if dataset_hash(im,lb)!=df[df.corruption_id==sid].dataset_hash.iloc[0]: raise ValueError('Regenerated corruption hash mismatch')
            fig,axs=plt.subplots(2,len(MODELS),figsize=(14,7),squeeze=False)
            for j,m in enumerate(MODELS): panel(axs[0,j],paths[i],clean[m][i],m+' clean'); panel(axs[1,j],im/(i+'.png'),records[m],m+' corrupted')
            fig.suptitle(f'{family} | image {i} | seed {meta["training_seed"]} | dashed green GT; cyan TP; red FP'); fig.tight_layout(); fig.savefig(a.out/f'{family}.pdf'); plt.close(fig)
        manifest.append(dict(family=family,image_id=i,scenario=scenario,delta_fn=best[0],delta_fp=best[1],tp_disagreement=best[2],counts=stats))
    (a.out/'failure_cases.json').write_text(json.dumps({'run':str(a.run),'confidence':VISUAL_THRESH,'matching_iou':.5,'selection':'maximum increase in FN, then FP, then TP disagreement; illustrative selected cases, not prevalence','cases':manifest},indent=2))
if __name__=='__main__': main()
