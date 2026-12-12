#!/usr/bin/env python3
"""Corrected AJSE benchmark: one training seed per run. No latency claim yet."""
import argparse, csv, json, os, random, shutil, subprocess, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from benchmark_protocol import *
from unified_evaluator import evaluate, model_from_checkpoint
from agrobench_metrics import summarize
from validate_protocol import validate_dataset, load_run
from provenance import atomic_json, hashes, EVAL_FILES, verify_selection, environment
from PIL import Image


def verify_corrupted_dataset(original_images, original_labels, corrupted_images, corrupted_labels, expected_n, original_label_hashes):
    originals=image_paths(original_images); paths=image_paths(corrupted_images)
    if len(paths)!=expected_n or {p.stem for p in paths}!={p.stem for p in originals}:
        raise RuntimeError('Corruption image inventory changed')
    if {p.name for p in Path(corrupted_labels).glob('*.txt')}!=set(original_label_hashes):
        raise RuntimeError('Corruption annotation inventory changed')
    for name,digest in original_label_hashes.items():
        if file_hash(Path(corrupted_labels)/name)!=digest: raise RuntimeError(f'Ground truth modified: {name}')
    for p in paths:
        with Image.open(p) as im:
            if p.suffix.lower()!='.png' or im.format!='PNG' or im.size!=(IMG_SIZE,IMG_SIZE) or im.mode!='RGB':
                raise RuntimeError(f'Invalid corrupted image: {p}')
            im.verify()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--training-seed',type=int,choices=TRAIN_SEEDS,required=True)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--smoke',action='store_true',help='Validation-only pilot: one condition per family; no publication metrics')
    ap.add_argument('--smoke-run',type=Path,help='Validated v3 pilot required for test evaluation')
    args=ap.parse_args()
    if args.smoke and args.training_seed!=PILOT_SEED: ap.error('Use the designated pilot seed')
    if not args.smoke:
        from provenance import verify_smoke_gate,verify_all_final
        if args.smoke_run is None: ap.error('--smoke-run required for test evaluation')
        verify_all_final(verify_smoke_gate(args.smoke_run))
        if args.batch!=8 or args.device!='cuda:0': ap.error('Frozen evaluation requires batch 8 and cuda:0')
    seed=args.training_seed
    if args.batch<=0: ap.error("Positive batch required")
    random.seed(CORRUPTION_SEED); np.random.seed(CORRUPTION_SEED); torch.manual_seed(CORRUPTION_SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(CORRUPTION_SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    split='val' if args.smoke else 'test'
    n=172 if args.smoke else 173
    images=DATASET/split/'images'; labels=DATASET/split/'labels'
    if len(image_paths(images))!=n: raise ValueError(f'Unexpected {split} image count')
    verified=validate_dataset()
    ds_hash=dataset_hash(images,labels)
    if ds_hash!=verified[split]: raise RuntimeError("Dataset mismatch")
    label_hashes={p.name:file_hash(p) for p in labels.glob("*.txt")}
    paths={m:checkpoint(m,seed,pilot=args.smoke) for m in MODELS}
    for p in paths.values():
        if not p.is_file(): raise FileNotFoundError(p)
    selections={m:verify_selection(m,seed,args.smoke,verified) for m in MODELS}
    ck_hash={m:file_hash(p) for m,p in paths.items()}
    # One seed per run keeps historical model column compatible and avoids pooling ARI denominators.
    run=RESULT_ROOT/f"AgroBench_Run_{'SMOKE_' if args.smoke else ''}seed{seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run.mkdir(parents=True,exist_ok=False)
    scenarios=list(scenario_grid())
    if args.smoke:
        first={}
        for s in scenarios: first.setdefault(s['family'],s)
        scenarios=list(first.values())
    if len(scenarios)!=(10 if args.smoke else 625) or len({s["corruption_id"] for s in scenarios})!=len(scenarios): raise RuntimeError("Invalid scenario inventory")
    source_hashes=hashes(EVAL_FILES)
    import ultralytics, torchvision, platform, importlib.metadata
    info={'environment':environment(),'status':'running','started_at':datetime.now().isoformat(),'source_hashes':source_hashes,'verified_partition_hashes':verified,'expected_result_rows':len(scenarios)*len(MODELS),'training_selections':selections,'gpu_name':torch.cuda.get_device_name(device) if device.type=='cuda' else None,'cuda_version':torch.version.cuda,'version':VERSION,'training_seed':seed,'corruption_seed':CORRUPTION_SEED,'split':split,'smoke':args.smoke,
          'dataset_sha256':ds_hash,'checkpoints':{m:{'path':str(p),'sha256':ck_hash[m]} for m,p in paths.items()},
          'python':platform.python_version(),'torch':torch.__version__,'torchvision':torchvision.__version__,'ultralytics':ultralytics.__version__,
          'numpy':np.__version__,'torchmetrics':importlib.metadata.version('torchmetrics'),'pycocotools':importlib.metadata.version('pycocotools'),
          'device':str(device),'img_size':IMG_SIZE,'batch':args.batch,'conf':CONF_THRESH,'nms_iou':NMS_IOU,'ap_iou':[i/100 for i in range(50,96,5)],
          'max_detections':MAX_DETECTIONS,'ap_max_detections':AP_MAX_DETECTIONS,'precision':'FP32','P_R_conf':VISUAL_THRESH,
          'latency':'Measured separately using benchmark_latency.py','scenarios':scenarios}
    atomic_json(run/'experiment.json',info)
    try:
        execute(args,seed,device,images,labels,n,ds_hash,paths,ck_hash,run,scenarios,info,source_hashes,label_hashes)
    except (Exception,KeyboardInterrupt) as exc:
        info.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error_type=type(exc).__name__,error_message=str(exc),failed_at=datetime.now().isoformat())
        atomic_json(run/'experiment.json',info)
        raise

def execute(args,seed,device,images,labels,n,ds_hash,paths,ck_hash,run,scenarios,info,source_hashes,label_hashes):
    import time
    started=time.perf_counter()
    # Load all models once, fail if any required checkpoint is missing.
    models={m:model_from_checkpoint(m,p,device) for m,p in paths.items()}
    complexity={}
    for m,model in models.items():
        network=model if m=='faster_rcnn' else model.model
        count=sum(p.numel() for p in network.parameters())
        complexity[m]=dict(n_parameters=count,params_m=count/1e6,parameter_memory_fp32_mib=4*count/1024**2,checkpoint_size_mib=paths[m].stat().st_size/1024**2)
    info['model_complexity']=complexity
    atomic_json(run/'experiment.json',info)
    tmp=run/'_temporary_corruption'; out_img=tmp/'images'; out_lbl=tmp/'labels'
    csv_path=run/'master_results.csv'
    fields=['model','training_seed','family','severity','corruption_id','seed','raw_params','dataset_hash','checkpoint_sha256','prediction_file','prediction_sha256',
            'conf_thresh','nms_iou','ap_max_detections','N_images','checkpoint_size_mib','n_parameters','params_m','parameter_memory_fp32_mib','gflops','P','R','mAP50','mAP5095','inf_ms_mean','inf_ms_std','FPS','gpu_mem_mb','mean_conf','prep_time_s']
    import time
    with csv_path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for i,s in enumerate(scenarios,1):
            family=s['family']; sid=s['corruption_id']; start=time.perf_counter()
            if family=='clean': img,lbl=images,labels; prep=0.; h=ds_hash
            else:
                subprocess.run([sys.executable,str(Path(__file__).with_name('prepare_valset.py')),
                    '--input-images',str(images),'--input-labels',str(labels),'--output-images',str(out_img),'--output-labels',str(out_lbl),
                    '--family',family,'--params',canonical(s['params']),'--seed',str(s['seed']),'--clear'],check=True)
                img,lbl=out_img,out_lbl; prep=time.perf_counter()-start; h=dataset_hash(img,lbl)
                verify_corrupted_dataset(images,labels,img,lbl,n,label_hashes)
            print(f'[{i}/{len(scenarios)}] {sid}',flush=True)
            for m,model in models.items():
                rel=Path('raw_predictions')/f'{m}_trainseed{seed}_{sid}.json'
                metrics=evaluate(m,model,img,lbl,device,run/rel,args.batch,n)
                row={'model':m,'training_seed':seed,'family':family,'severity':s['severity'],'corruption_id':sid,'seed':s['seed'],'raw_params':canonical(s['params']),
                     'dataset_hash':h,'checkpoint_sha256':ck_hash[m],'prediction_file':str(rel),'prediction_sha256':file_hash(run/rel),'conf_thresh':CONF_THRESH,
                     'nms_iou':NMS_IOU if m!='rt_detr' else '', 'ap_max_detections':AP_MAX_DETECTIONS,
                     **complexity[m],
                     'gflops':'','inf_ms_mean':'','inf_ms_std':'','FPS':'','gpu_mem_mb':'','prep_time_s':prep,**metrics}
                writer.writerow(row); f.flush()
            if dataset_hash(img,lbl)!=h: raise RuntimeError(f'Evaluation inputs changed: {sid}')
    df=pd.read_csv(csv_path)
    if hashes(EVAL_FILES)!=source_hashes or any(file_hash(p)!=ck_hash[m] for m,p in paths.items()) or dataset_hash(images,labels)!=ds_hash: raise RuntimeError('Source, checkpoint or dataset changed')
    # Reuse the downstream validator before marking the run complete.
    from validate_protocol import verify_inventory
    verify_inventory(run,info,df,args.smoke,True)
    if not args.smoke:
        overall,family,corr=summarize(df)
        overall.to_csv(run/'summary_overall.csv',index=False); family.to_csv(run/'summary_per_model.csv',index=False)
        corr.to_csv(run/'ari_details.csv',index=False)
        corr.rename(columns={'model':'Model','family':'Family','severity':'Severity','mAP50':'mAP'}).to_csv(run/'robustness_curve.csv',index=False)
        clean=df[df.family=='clean'].sort_values('mAP50',ascending=False).reset_index(drop=True); clean['Rank']=clean.mAP50.rank(method='min',ascending=False).astype(int)
        clean[['Rank','model','mAP50']].to_csv(run/'clean_ranking.csv',index=False)
        ranking=overall.sort_values('ARI',ascending=False).reset_index(drop=True); ranking['Rank']=ranking.ARI.rank(method='min',ascending=False).astype(int)
        ranking[['Rank','Model','ARI']].to_csv(run/'robustness_ranking.csv',index=False)
        for fam in FAMILY_GRIDS: df[df.family==fam].to_csv(run/f'{fam}.csv',index=False)
        print(overall.to_string(index=False))
    else: print('SMOKE ONLY: no publication summaries written')
    if tmp.exists(): shutil.rmtree(tmp)
    info.update(status='completed',completed_at=datetime.now().isoformat(),result_rows=len(df),inventory_verified=True,master_results_sha256=file_hash(csv_path),benchmark_elapsed_seconds=time.perf_counter()-started)
    atomic_json(run/'experiment.json',info)
    print(f'Completed {len(df)} verified evaluations')
    print(run)
if __name__=='__main__': main()
