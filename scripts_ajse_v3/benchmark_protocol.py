"""Versioned settings for the corrected AJSE experiment (not a published release)."""
import hashlib, json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data_70_15_15_corrected'
DATA_YAML = DATASET / 'data.yaml'
TRAIN_ROOT = ROOT / 'Trains' / 'runs' / 'train_agro_v3'
RESULT_ROOT = ROOT / 'Benchmark_Results_v3'
IMG_SIZE = 416
CONF_THRESH = 0.001
NMS_IOU = 0.60
MAX_DETECTIONS = 300  # native post-processing limit
AP_MAX_DETECTIONS = 100  # standard COCO AP limit
VISUAL_THRESH = 0.25  # fixed operating point for P/R, NOT for AP
TRAIN_SEEDS = (4517, 6029, 7919)
PILOT_SEED = TRAIN_SEEDS[0]
OPTIMIZATION_SEEDS = (1004, 2026, 3407)
CORRUPTION_SEED = 1004
VERSION = '1.3.0-ajse-draft'
MODELS = {'yolov8n':'yolov8n.pt', 'yolo11n':'yolo11n.pt', 'rt_detr':'rtdetr-l.pt', 'faster_rcnn':None}
EXTENSIONS = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}
FAMILY_GRIDS = {
    'lowpass': [{'cutoff': x} for x in [0.06,0.08,0.085,0.10,0.12]],
    'downup': [{'scale': s} for s in [0.70,0.50,0.40,0.30]],
    'motion': [{'ksize': k,'angle':a} for k in [11,21] for a in [-15,0,15]],
    'fog': [{'beta': b,'A':a} for b in [0.05,0.08,0.11,0.14] for a in [200,220,240]],
    'jpeg': [{'quality': q} for q in [60,40,30,20,10]],
    'cutout': [{'boxes':c,'max_frac':f} for c in [2,4,6,8] for f in [0.10,0.20,0.30]],
    'vignette': [{'strength':v} for v in [0.40,0.70]],
    'posterize': [{'bits':n} for n in [5,3]],
    'colorcast': [dict(zip(('r','g','b'),t)) for t in [(1.5,0.8,0.6),(1.3,1.0,0.8),(1.1,1.2,0.8),(0.9,1.3,1.2)]],
}

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)

def scenario_id(family, params, seed):
    return family+'_'+hashlib.sha256(canonical({'family':family,'params':params,'seed':seed}).encode()).hexdigest()[:20]

def scenario_grid():
    yield dict(family='clean',severity=0,params={},seed=0,corruption_id=scenario_id('clean',{},0))
    for family,grid in FAMILY_GRIDS.items():
        for bright,blur,noise in product([0.70,1.00,1.18],[0,2],[0.0,12.52]):
            for index,p in enumerate(grid,1):
                params={**p,'b_bright':bright,'b_blur':blur,'b_noise':noise}
                yield dict(family=family,severity=index,params=params,seed=CORRUPTION_SEED,corruption_id=scenario_id(family,params,CORRUPTION_SEED))

def image_paths(folder):
    paths=sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths or len({p.stem for p in paths})!=len(paths):
        raise ValueError(f'Empty folder or duplicate image stems: {folder}')
    return paths

def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def dataset_hash(images,labels):
    records=[]
    for p in image_paths(images):
        q=Path(labels)/(p.stem+'.txt')
        records.append([p.name,file_hash(p),q.name,file_hash(q)])
    return hashlib.sha256(canonical(records).encode()).hexdigest()

def checkpoint(model,seed,pilot=False):
    base=TRAIN_ROOT.parent/'train_agro_v3_pilot' if pilot else TRAIN_ROOT
    return base/f'{model}_seed{seed}'/'weights'/'selected.pt'


def verify_training_yaml():
    import yaml
    data=yaml.safe_load(DATA_YAML.read_text())
    root=Path(data.get('path') or DATA_YAML.parent)
    if not root.is_absolute(): raise ValueError('Set path in data.yaml to the absolute corrected dataset root')
    if root.resolve()!=DATASET.resolve(): raise ValueError('YAML root is not the corrected dataset')
    for split,count in [('train',807),('val',172),('test',173)]:
        folder=(root / data[split]).resolve()
        if folder!=(DATASET/split/'images').resolve(): raise ValueError(f'Unexpected YAML path for {split}: {folder}')
        if len(image_paths(folder))!=count: raise ValueError(f'Unexpected image count for {split}')
    if data.get('nc',1)!=1 or len(data['names'])!=1: raise ValueError('Expected one class')


FROZEN_CONFIG_SHA256 = "84420d49aa8df4fe7dc97dd4371d8d07702d235b14b6dfd6dbdaf15516a6c3ee"
def frozen_config():
    p=Path(__file__).with_name('frozen_training_config.json')
    if file_hash(p)!=FROZEN_CONFIG_SHA256: raise RuntimeError('Frozen configuration changed')
    c=json.loads(p.read_text())
    if c['version']!=VERSION or tuple(c['final_training_seeds'])!=TRAIN_SEEDS or c['pilot_seed']!=PILOT_SEED or set(c['models'])!=set(MODELS): raise RuntimeError('Frozen configuration identity mismatch')
    return c
