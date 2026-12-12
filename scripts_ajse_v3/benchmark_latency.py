#!/usr/bin/env python3
"""Batch-1 synchronized file-to-CPU-detections latency, not pure backbone time."""
import argparse,json,time,platform,importlib.metadata,gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from benchmark_protocol import *
from unified_evaluator import model_from_checkpoint,normalize_prediction
from validate_protocol import validate_dataset
from provenance import verify_selection,hashes


def predict_one(name,model,path,device):
    if name=='faster_rcnn':
        with Image.open(path) as im: a=np.array(im.convert('RGB'),copy=True)
        x=torch.from_numpy(a).permute(2,0,1).float().div(255).to(device)
        o=model([x])[0]
        return normalize_prediction(o['boxes'],o['scores'],o['labels']-1)
    r=model.predict(source=str(path),imgsz=IMG_SIZE,batch=1,device=str(device),conf=CONF_THRESH,iou=NMS_IOU,max_det=MAX_DETECTIONS,half=False,rect=False,augment=False,verbose=False,save=False)[0]
    return normalize_prediction(r.boxes.xyxy,r.boxes.conf,r.boxes.cls)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--device',default='cuda:0'); p.add_argument('--warmup',type=int,default=20); p.add_argument('--repeats',type=int,default=3); p.add_argument('--pilot',action='store_true'); p.add_argument('--smoke-run',type=Path); a=p.parse_args()
    if a.warmup<1 or a.repeats<1: p.error('Positive warmup and repeats required')
    device=torch.device(a.device)
    if device.type!='cuda' or not torch.cuda.is_available(): raise RuntimeError('GPU timing requires CUDA')
    if not a.pilot:
        from provenance import verify_smoke_gate,verify_all_final
        if a.smoke_run is None: p.error('--smoke-run required for test timing')
        verify_all_final(verify_smoke_gate(a.smoke_run))
    verified=validate_dataset()
    a.out.mkdir(parents=True,exist_ok=False); split='val' if a.pilot else 'test'; paths=image_paths(DATASET/split/'images'); seeds=(PILOT_SEED,) if a.pilot else TRAIN_SEEDS
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    def sync(): torch.cuda.synchronize(device)
    rng=np.random.default_rng(812); order=[rng.permutation(len(paths)) for _ in range(a.repeats)]
    jobs=[(m,s) for s in seeds for m in MODELS]; rng.shuffle(jobs)
    rows=[]
    with torch.inference_mode():
        for name,seed in jobs:
            verify_selection(name,seed,a.pilot,verified)
            ck=checkpoint(name,seed,a.pilot); ckhash=file_hash(ck); model=model_from_checkpoint(name,ck,device)
            for i in range(a.warmup): predict_one(name,model,paths[i%len(paths)],device)
            sync()
            for rep,indices in enumerate(order):
                for i in indices:
                    path=paths[i]; sync(); t=time.perf_counter_ns(); pred=predict_one(name,model,path,device); sync(); ms=(time.perf_counter_ns()-t)/1e6
                    rows.append(dict(model=name,training_seed=seed,repeat=rep,image_id=path.stem,latency_ms=ms,checkpoint_sha256=ckhash))
            if file_hash(ck)!=ckhash: raise RuntimeError("Checkpoint changed during latency benchmark")
            del model; gc.collect(); torch.cuda.empty_cache()
    df=pd.DataFrame(rows); df.to_csv(a.out/'latency_samples.csv',index=False)
    agg=df.groupby(['model','training_seed']).latency_ms.agg(mean_ms='mean',sd_ms='std',median_ms='median',p95_ms=lambda x:x.quantile(.95),n='size').reset_index(); agg['serial_images_per_s']=1000/agg.mean_ms; agg.to_csv(a.out/'latency_per_seed.csv',index=False)
    meta=dict(pilot=a.pilot,split=split,device=str(device),gpu=torch.cuda.get_device_name(device),torch=torch.__version__,cuda=torch.version.cuda,python=platform.python_version(),platform=platform.platform(),batch=1,precision='FP32',warmup=a.warmup,repeats=a.repeats,conf=CONF_THRESH,nms=NMS_IOU,max_det=MAX_DETECTIONS,dataset_sha256=dataset_hash(DATASET/split/'images',DATASET/split/'labels'),boundary='image path to normalized CPU predictions; synchronized; no AP, plotting, or output writing; OS cache not cleared',order=jobs,ultralytics=importlib.metadata.version('ultralytics'),torchvision=importlib.metadata.version('torchvision'))
    if dataset_hash(DATASET/split/'images',DATASET/split/'labels')!=verified[split]: raise RuntimeError('Latency dataset changed')
    meta['source_hashes']=hashes(('benchmark_latency.py','benchmark_protocol.py','unified_evaluator.py'))
    (a.out/'latency_metadata.json').write_text(json.dumps(meta,indent=2)); print(agg.to_string(index=False))
if __name__=='__main__': main()
