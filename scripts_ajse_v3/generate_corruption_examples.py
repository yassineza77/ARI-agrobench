#!/usr/bin/env python3
"""Recreate benchmark corruptions on a fixed, documented validation image."""
import argparse, json, random, subprocess, sys, tempfile
from pathlib import Path
from itertools import product
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from benchmark_protocol import *
from validate_protocol import validate_dataset

def regenerate(images,labels,scenario,out):
    subprocess.run([sys.executable,str(Path(__file__).with_name('prepare_valset.py')),'--input-images',str(images),'--input-labels',str(labels),'--output-images',str(out/'images'),'--output-labels',str(out/'labels'),'--family',scenario['family'],'--params',canonical(scenario['params']),'--seed',str(scenario['seed']),'--clear'],check=True)
    return out/'images',out/'labels'

def grid(paths,titles,out):
    cols=min(4,len(paths)); rows=(len(paths)+cols-1)//cols
    fig,axs=plt.subplots(rows,cols,figsize=(3.3*cols,3.6*rows),squeeze=False)
    for ax in axs.flat: ax.axis('off')
    for ax,p,t in zip(axs.flat,paths,titles):
        with Image.open(p) as im: ax.imshow(im.convert('RGB'))
        ax.set_title(t,fontsize=8,wrap=True)
    fig.tight_layout(); fig.savefig(out,dpi=180); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--image-id'); a=p.parse_args(); validate_dataset()
    images=DATASET/'val/images'; labels=DATASET/'val/labels'; paths=image_paths(images)
    # Fixed middle image, not chosen based on detector success.
    source=next((x for x in paths if x.stem==a.image_id),None) if a.image_id else paths[len(paths)//2]
    if source is None: p.error('Unknown validation image ID')
    a.out.mkdir(parents=True,exist_ok=False); manifest=[]
    all_s=list(scenario_grid()); neutral={'b_bright':1.,'b_blur':0,'b_noise':0.}
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        for family in FAMILY_GRIDS:
            scenarios=[s for s in all_s if s['family']==family and all(s['params'][k]==v for k,v in neutral.items())]
            output=[source]; titles=['Clean']
            for s in scenarios:
                im,lb=regenerate(images,labels,s,tmp)
                dest=a.out/f"{s['corruption_id']}.png"; shutil.copy2(im/(source.stem+'.png'),dest); output.append(dest)
                titles.append(', '.join(f'{k}={v}' for k,v in s['params'].items() if k not in neutral)); manifest.append({**s,'file':dest.name,'sha256':file_hash(dest)})
            grid(output,titles,a.out/f'{family}.pdf')
        scenarios=[s for s in all_s if s['family']=='fog' and s['severity']==1]; output=[source]; titles=['Clean']
        for s in scenarios:
            im,lb=regenerate(images,labels,s,tmp); dest=a.out/f"{s['corruption_id']}.png"
            if not dest.exists(): shutil.copy2(im/(source.stem+'.png'),dest)
            output.append(dest); titles.append(', '.join(f'{k}={s["params"][k]}' for k in neutral)); manifest.append({**s,'file':dest.name,'sha256':file_hash(dest)})
        grid(output,titles,a.out/'compound_modulation.pdf')
    (a.out/'examples.json').write_text(json.dumps({'split':'val','image_id':source.stem,'source_sha256':file_hash(source),'scenarios':manifest},indent=2))
if __name__=='__main__': main()
