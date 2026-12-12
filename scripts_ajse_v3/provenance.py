"""Training and evaluation provenance, without changing the scientific protocol."""
import json, math, csv, platform, importlib.metadata
from pathlib import Path
from benchmark_protocol import file_hash, DATASET, checkpoint, frozen_config, FROZEN_CONFIG_SHA256, VERSION, TRAIN_SEEDS, PILOT_SEED, MODELS

TRAIN_FILES=('train_ultralytics.py','train_faster_rcnn.py','benchmark_protocol.py','unified_evaluator.py','provenance.py','validate_protocol.py','frozen_training.py','frozen_training_config.json')
EVAL_FILES=('run_agrobench.py','benchmark_protocol.py','prepare_valset.py','unified_evaluator.py','agrobench_metrics.py','validate_protocol.py','provenance.py','frozen_training_config.json','paired_bootstrap.py')

def hashes(names):
    return {n:file_hash(Path(__file__).resolve().parent/n) for n in names}

def atomic_json(path,data):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)); tmp.replace(path)

def selection(history,epochs):
    with open(history,newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=epochs: raise ValueError('Incomplete validation history')
    indices=[int(r['epoch']) if 'epoch' in r else int(Path(r['checkpoint']).stem[5:])+1 for r in rows]
    if indices!=list(range(1,epochs+1)): raise ValueError(f'Unexpected epoch sequence: {indices}')
    keys=[(float(r['mAP50']),float(r['mAP5095'])) for r in rows]
    if any(not math.isfinite(v) or not 0<=v<=1 for k in keys for v in k): raise ValueError('Invalid validation AP')
    i=max(range(epochs),key=lambda i:keys[i]); return indices[i],keys[i]

def environment():
    names=('torch','torchvision','ultralytics','numpy','pandas','scipy','pillow','pycocotools','torchmetrics','albumentations','opencv-python','scikit-image')
    result={'python':platform.python_version()}
    for n in names:
        try: result[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError: result[n]=None
    return result

def verify_training_histories(run,r):
    n=r['training_epochs']; run=Path(run)
    for name,key in [('augmentation_counts.csv','augmentation_counts_sha256'),('optimizer_updates.csv','optimizer_update_history_sha256')]:
        if file_hash(run/name)!=r[key]: raise ValueError(f'Modified {name}')
    with (run/'augmentation_counts.csv').open() as f: rows=list(csv.DictReader(f))
    if len(rows)!=n: raise ValueError('Incomplete augmentation history')
    # Recompute the exact per-image schedule from frozen train filenames.
    from collections import Counter
    from frozen_training import code_for
    from benchmark_protocol import image_paths
    stems=[p.stem for p in image_paths(DATASET/'train/images')]
    for e,row in enumerate(rows):
        expected=Counter(code_for('d4',r['training_seed'],stem,e) for stem in stems)
        if int(row['epoch'])!=e+1 or int(row['n_images'])!=807 or [int(row[f'code_{i}']) for i in range(8)]!=[expected[i] for i in range(8)]: raise ValueError('Augmentation schedule mismatch')
    with (run/'optimizer_updates.csv').open() as f: rows=list(csv.DictReader(f))
    if len(rows)!=n: raise ValueError('Incomplete update history')
    last=0
    for e,row in enumerate(rows):
        current=int(row['cumulative_updates']); lrs=json.loads(row['group_lrs'])
        if int(row['epoch'])!=e+1 or not 0<=current-last<=101 or current-last!=int(row['updates_this_epoch']) or int(row['accumulation_end_epoch'])<1 or len(lrs)!=len(r['optimizer_groups']) or any(not math.isfinite(x) or x<0 for x in lrs): raise ValueError('Invalid optimizer history')
        last=current
    if last<=0: raise ValueError('No successful optimizer updates')


def verify_selection(model,seed,pilot,partition_hashes,epochs=None):
    frozen=frozen_config(); spec=frozen['models'][model]
    if seed not in TRAIN_SEEDS or (pilot and seed!=PILOT_SEED): raise ValueError('Unexpected seed')
    ck=checkpoint(model,seed,pilot); run=ck.parent.parent; hist=run/'common_validation.csv'
    r=json.loads((run/'checkpoint_selection.json').read_text())
    expected=1 if pilot else frozen['epochs']
    if epochs is not None and epochs!=expected: raise ValueError('Non-frozen epoch budget')
    if (r['model'],r['training_seed'],r['pilot'],r['training_epochs'])!=(model,seed,pilot,expected): raise ValueError('Wrong training identity')
    if r['status']!='completed' or r['version']!=VERSION or r['frozen_config_sha256']!=FROZEN_CONFIG_SHA256 or r['regime']!='d4' or r['device']!=frozen['device']: raise ValueError('Wrong frozen protocol')
    if r['environment']!=environment() or r['environment']!=frozen['environment']: raise ValueError('Training environment differs')
    if r['partition_hashes']!=partition_hashes or partition_hashes!=frozen['partition_hashes'] or r['source_hashes']!=hashes(TRAIN_FILES): raise ValueError('Training provenance differs from current protocol')
    if r['optimization']!=spec['optimization'] or r['config_id']!=spec['config_id']: raise ValueError('Optimization mismatch')
    if r['initial_weights']['sha256']!=spec['initial_weights_sha256'] or file_hash(r['initial_weights']['path'])!=spec['initial_weights_sha256']: raise ValueError('Pretrained weights mismatch')
    from frozen_training import verify_effective
    verify_effective(r,True)
    if file_hash(ck)!=r['selected_checkpoint_sha256'] or file_hash(hist)!=r['validation_history_sha256']: raise ValueError('Training artifact changed')
    epoch,key=selection(hist,expected)
    if (epoch,*key)!=(r['selected_epoch'],r['validation_AP50'],r['validation_AP50_95']): raise ValueError('Selection mismatch')
    verify_training_histories(run,r)
    return r


def verify_smoke_gate(path):
    from validate_protocol import validate_dataset,load_run,verify_smoke_parity
    if path is None: raise ValueError('A completed v3 smoke run is required')
    verified=validate_dataset(); meta,df=load_run(path,True)
    if meta['source_hashes']!=hashes(EVAL_FILES) or meta['verified_partition_hashes']!=verified or meta['training_seed']!=PILOT_SEED or meta['environment']!=environment(): raise ValueError('Smoke protocol mismatch')
    for m in MODELS:
        if verify_selection(m,PILOT_SEED,True,verified)!=meta['training_selections'][m]: raise ValueError('Smoke training provenance mismatch')
    verify_smoke_parity(path,df)
    return verified


def verify_all_final(verified):
    return {(m,s):verify_selection(m,s,False,verified) for s in TRAIN_SEEDS for m in MODELS}
