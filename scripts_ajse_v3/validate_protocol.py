#!/usr/bin/env python3
"""Fail-closed checks for corrected dataset and completed benchmark runs."""
import argparse, json, subprocess, sys
from pathlib import Path
import pandas as pd
import numpy as np
from benchmark_protocol import *
from agrobench_metrics import summarize


def validate_dataset(require_checksums=True):
    verify_training_yaml()
    seen=set(); hashes=set(); stats={}
    for split,n,boxes in [('train',807,1151),('val',172,243),('test',173,239)]:
        im=DATASET/split/'images'; lb=DATASET/split/'labels'; paths=image_paths(im)
        if {p.stem for p in paths}!={p.stem for p in lb.glob('*.txt')}: raise ValueError(f'Label inventory mismatch {split}')
        count=0
        from PIL import Image
        for p in paths:
            if p.stem in seen or not p.stem.isdigit(): raise ValueError(f'Duplicate or non-original identifier: {p}')
            seen.add(p.stem)
            with Image.open(p) as img:
                if img.size!=(IMG_SIZE,IMG_SIZE): raise ValueError(f'Wrong dimensions {p}')
                h=hashlib.sha256(img.convert('RGB').tobytes()).hexdigest()
            if h in hashes: raise ValueError(f'Duplicate pixels {p}')
            hashes.add(h)
            rows=(lb/(p.stem+'.txt')).read_text().splitlines(); valid=set()
            for row in rows:
                if not row.strip(): continue
                vals=tuple(map(float,row.split()))
                if len(vals)!=5 or not np.isfinite(vals).all(): raise ValueError(f'Invalid label {p}')
                c,x,y,w,h=vals
                if c!=0 or w<=0 or h<=0 or min(x-w/2,y-h/2)<-1e-6 or max(x+w/2,y+h/2)>1+1e-6 or vals in valid: raise ValueError(f'Invalid/duplicate box {p}')
                valid.add(vals)
            if not valid: raise ValueError(f'Empty labels {p}')
            count+=len(valid)
        if len(paths)!=n or count!=boxes: raise ValueError(f'Unexpected counts {split}: {len(paths)}, {count}')
        stats[split]=dataset_hash(im,lb)
    sums=DATASET/'SHA256SUMS.txt'; manifest=DATASET/'DATASET_HASH.txt'
    if require_checksums:
        if not sums.is_file() or not manifest.is_file(): raise FileNotFoundError('Copy final publication checksum files into corrected dataset root first')
        subprocess.run(['sha256sum','--strict','--check',manifest.name],cwd=DATASET,check=True,stdout=subprocess.DEVNULL)
        # The published archive hashes a portable YAML. Local training uses an
        # absolute path in YAML; verify its semantics above, and verify every
        # image and annotation byte against the original published manifest.
        listed={}
        for line in sums.read_text().splitlines():
            if not line.strip(): continue
            digest,rel=line.split(maxsplit=1); rel=rel.lstrip('*').removeprefix('./')
            if rel in listed: raise ValueError('Duplicate checksum entry')
            listed[rel]=digest
        actual={str(p.relative_to(DATASET)) for s in ('train','val','test') for d in ('images','labels') for p in (DATASET/s/d).iterdir() if p.is_file() and (p.suffix.lower() in EXTENSIONS if d=='images' else p.suffix=='.txt')}
        if actual!=set(listed)-{'data.yaml'}: raise ValueError('Checksum inventory mismatch')
        for rel in actual:
            if file_hash(DATASET/rel)!=listed[rel]: raise ValueError(f'Published checksum mismatch: {rel}')
    frozen=frozen_config()
    if stats!=frozen['partition_hashes']: raise ValueError('Partition differs from frozen optimization dataset')
    if require_checksums and file_hash(sums)!=frozen['dataset_manifest_sha256']: raise ValueError('Published checksum manifest differs from frozen archive')
    return stats


def load_run(run,smoke=False,check_files=True):
    run=Path(run); meta=json.loads((run/'experiment.json').read_text()); path=run/'master_results.csv'
    if meta.get('status')!='completed' or meta.get('inventory_verified') is not True or file_hash(path)!=meta.get('master_results_sha256'): raise ValueError('Uncompleted or modified run')
    df=pd.read_csv(path)
    if len(df)!=meta.get('result_rows'): raise ValueError('Result count mismatch')
    verify_inventory(run,meta,df,smoke,check_files)
    return meta,df


def verify_inventory(run,meta,df,smoke,check_files=True):
    run=Path(run)
    if len(df)!=meta['expected_result_rows']: raise ValueError('Expected result count mismatch')
    if meta['version']!=VERSION or meta['smoke']!=smoke or meta['split']!=('val' if smoke else 'test'): raise ValueError(f'Unexpected protocol or split: {run}')
    seed=meta['training_seed']; n=172 if smoke else 173
    expected=list(scenario_grid())
    if smoke:
        first={}
        for s in expected: first.setdefault(s['family'],s)
        expected=list(first.values())
    if meta['verified_partition_hashes'][meta['split']]!=meta['dataset_sha256']: raise ValueError('Partition fingerprint mismatch')
    if set(meta['training_selections'])!=set(MODELS): raise ValueError('Missing training selections')
    for m in MODELS:
        r=meta['training_selections'][m]
        if (r['model'],r['training_seed'],r['pilot'],r['training_epochs'])!=(m,seed,smoke,1 if smoke else 100) or r['partition_hashes']!=meta['verified_partition_hashes'] or r['selected_checkpoint_sha256']!=meta['checkpoints'][m]['sha256']: raise ValueError('Invalid selection provenance')
    for m,r in meta['training_selections'].items():
        spec=frozen_config()['models'][m]
        if r.get('status')!='completed' or r.get('version')!=VERSION or r.get('frozen_config_sha256')!=FROZEN_CONFIG_SHA256 or r.get('config_id')!=spec['config_id'] or r.get('optimization')!=spec['optimization'] or r.get('regime')!='d4': raise ValueError('Selection is not from frozen v3 protocol')
    if meta['scenarios']!=expected: raise ValueError('Scenario metadata mismatch')
    if seed not in TRAIN_SEEDS or (smoke and seed!=PILOT_SEED): raise ValueError('Unexpected training seed')
    if set(df.model)!=set(MODELS) or set(df.training_seed)!={seed} or len(df)!=len(expected)*len(MODELS): raise ValueError('Incomplete run')
    if df.duplicated(['model','corruption_id']).any() or set(df.N_images)!={n}: raise ValueError('Duplicate rows or wrong test size')
    ids={s['corruption_id']:s for s in expected}
    if set(zip(df.model,df.corruption_id))!={(m,sid) for m in MODELS for sid in ids}: raise ValueError('Incomplete condition inventory')
    if df.dataset_hash.isna().any() or df.prediction_file.isna().any(): raise ValueError('Missing fingerprints or prediction paths')
    seen=set()
    for r in df.itertuples():
        s=ids[r.corruption_id]
        if (r.family,int(r.seed),int(r.severity),json.loads(r.raw_params))!=(s['family'],s['seed'],s['severity'],s['params']): raise ValueError('Scenario mismatch')
        if r.checkpoint_sha256!=meta['checkpoints'][r.model]['sha256']: raise ValueError('Checkpoint mismatch')
        if check_files:
            p=(run/r.prediction_file).resolve()
            if not p.is_relative_to(run.resolve()) or not p.is_file(): raise FileNotFoundError(p)
            if p in seen or p.stat().st_size==0 or file_hash(p)!=r.prediction_sha256: raise ValueError(f'Duplicate or modified prediction: {p}')
            seen.add(p)
    if (df.groupby('corruption_id').dataset_hash.nunique()!=1).any(): raise ValueError('Different corrupted inputs across models')
    if set(df[df.family=='clean'].dataset_hash)!={meta['dataset_sha256']}: raise ValueError('Clean dataset mismatch')
    if not np.isfinite(df[['mAP50','mAP5095']]).all().all() or not df[['mAP50','mAP5095']].apply(lambda x:x.between(0,1)).all().all(): raise ValueError('Invalid AP')
    if not smoke: summarize(df)
    return meta,df


def load_runs(runs):
    results=[load_run(p) for p in runs]
    if len(results)!=len(TRAIN_SEEDS) or {m['training_seed'] for m,d in results}!=set(TRAIN_SEEDS): raise ValueError('Exactly one complete run per training seed required')
    first,base=results[0]
    keys=['environment','source_hashes','verified_partition_hashes','python','device','gpu_name','cuda_version','version','dataset_sha256','corruption_seed','img_size','batch','conf','nms_iou','ap_iou','max_detections','ap_max_detections','precision','P_R_conf','torch','torchvision','ultralytics','numpy','torchmetrics','pycocotools']
    for meta,df in results[1:]:
        for k in keys:
            if k not in meta or k not in first or meta[k]!=first[k]: raise ValueError(f'Protocol/environment differs across seeds: {k}')
        for m in MODELS:
            a,b=meta['training_selections'][m],first['training_selections'][m]
            for k in ('source_hashes','partition_hashes','initial_weights','training_epochs','environment','optimization','config_id','frozen_config_sha256'):
                if a[k]!=b[k]: raise ValueError(f'Training provenance differs: {m} {k}')
        if not df.groupby('corruption_id').dataset_hash.first().sort_index().equals(base.groupby('corruption_id').dataset_hash.first().sort_index()): raise ValueError('Corrupted image bytes differ across seeds')
    return results


def verify_smoke_parity(run,df):
    from paired_bootstrap import prepare,sample_ap,target_signature
    from unified_evaluator import ground_truth
    paths=image_paths(DATASET/'val/images'); ids=sorted(p.stem for p in paths)
    ref={p.stem:{k:v.tolist() for k,v in ground_truth(p,DATASET/'val/labels').items()} for p in paths}
    for r in df.itertuples():
        records=json.loads((Path(run)/r.prediction_file).read_text())
        if target_signature(records)!=ref: raise ValueError('Ground truth differs from frozen validation labels')
        v=sample_ap(prepare(records,ids),np.ones(len(ids),dtype=int))
        if abs(v-r.mAP50)>2e-6: raise ValueError(f'AP parity failed: {r.prediction_file}')
    print('Validation smoke inventory and AP50 parity passed')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--runs',nargs='+',type=Path); p.add_argument('--smoke',type=Path); p.add_argument('--skip-checksums',action='store_true',help='Development only'); a=p.parse_args()
    verified=validate_dataset(not a.skip_checksums); print(json.dumps(verified,indent=2))
    if a.smoke:
        from provenance import hashes,EVAL_FILES
        meta,df=load_run(a.smoke,True)
        if meta['verified_partition_hashes']!=verified or meta['source_hashes']!=hashes(EVAL_FILES): raise ValueError('Smoke provenance mismatch')
        verify_smoke_parity(a.smoke,df)
    if a.runs: load_runs(a.runs); print('All three full runs match protocol')
if __name__=='__main__': main()
