#!/usr/bin/env python3
"""Frozen D4 training adapter derived from the audited optimization implementation."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import torch

MODELS = ('yolov8n', 'yolo11n', 'rt_detr', 'faster_rcnn')
from benchmark_protocol import TRAIN_SEEDS as SEEDS, frozen_config, checkpoint, VERSION, PILOT_SEED
REGIMES = {'flip': (0, 4), 'd4': tuple(range(8))}
SIZE = 416


def code_for(regime, seed, stem, epoch):
    """Uniform balanced permutation per image per block; epoch is zero-based.
    The same seed, stem and epoch produce the same transform for every detector.
    No dependency on shuffle order, native RNG, or GPU operations.
    """
    codes = REGIMES[regime]
    block, offset = divmod(epoch, len(codes))
    prefix = f'agro-d4-v1|{regime}|{seed}|{stem}|{block}|'
    order = sorted(codes, key=lambda c: hashlib.sha256((prefix + str(c)).encode()).digest())
    return order[offset]


def transform(image, boxes, code):
    """CHW square image; normalized xywh boxes. CCW quarter turns then hflip.
    Pixel permutation only. Coordinates are continuous image-edge coordinates.
    Works with uint8 and float images, including empty box tensors.
    """
    if code not in range(8) or image.ndim != 3 or image.shape[-1] != image.shape[-2]:
        raise ValueError('Expected code 0..7 and a square CHW image')
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not torch.isfinite(boxes).all():
        raise ValueError('Expected finite normalized Nx4 xywh boxes')
    if len(boxes):
        if (boxes[:, 2:] <= 0).any() or (boxes[:, :2] - boxes[:, 2:] / 2 < -1e-5).any() or (boxes[:, :2] + boxes[:, 2:] / 2 > 1+1e-5).any():
            raise ValueError('Invalid input box geometry')
    k = code % 4
    out = boxes.clone()
    for _ in range(k):
        x, y, w, h = out.unbind(1)
        out = torch.stack((y, 1-x, h, w), dim=1)
    img = torch.rot90(image, k, dims=(-2, -1)) if k else image
    if code >= 4:
        img = torch.flip(img, dims=(-1,))
        out[:, 0] = 1-out[:, 0]
    return img.contiguous(), out


def xyxy_to_xywh(b, size):
    return torch.cat(((b[:, :2]+b[:, 2:])/(2*size), (b[:, 2:]-b[:, :2])/size), 1)


def xywh_to_xyxy(b, size):
    return torch.cat((b[:, :2]-b[:, 2:]/2, b[:, :2]+b[:, 2:]/2), 1)*size


class AugmentationAudit:
    def __init__(self, paths, regime, seed, epochs):
        self.paths = {p.stem: p.resolve() for p in paths}
        self.regime, self.seed, self.epochs = regime, seed, epochs
        self.seen = {}
        self.counts = {}

    def apply(self, image, boxes, path, epoch):
        path = Path(path)
        if self.paths.get(path.stem) != path.resolve() or not 0 <= epoch < self.epochs:
            raise RuntimeError(f'Not a valid training image/epoch: {path}, {epoch}')
        if tuple(image.shape[-2:]) != (SIZE, SIZE):
            raise RuntimeError('Unexpected training resolution')
        seen = self.seen.setdefault(epoch, set())
        if path.stem in seen:
            raise RuntimeError(f'Duplicate training visit: {path.stem} epoch {epoch+1}')
        seen.add(path.stem)
        code = code_for(self.regime, self.seed, path.stem, epoch)
        self.counts.setdefault(epoch, Counter())[code] += 1
        return transform(image, boxes, code)

    def finish(self, path):
        if set(self.seen) != set(range(self.epochs)) or any(s != set(self.paths) for s in self.seen.values()):
            raise RuntimeError('Incomplete or inconsistent augmentation inventory')
        with Path(path).open('x', newline='') as f:
            w = csv.writer(f)
            w.writerow(['epoch', 'n_images', *[f'code_{i}' for i in range(8)]])
            for e in range(self.epochs):
                expected = Counter(code_for(self.regime, self.seed, s, e) for s in self.paths)
                if expected != self.counts[e]:
                    raise RuntimeError('Augmentation schedule mismatch')
                w.writerow([e+1, len(self.paths), *[expected[i] for i in range(8)]])


def self_test():
    # Synthetic non-symmetric image; an exactly aligned rectangular box.
    n = 8
    image = torch.arange(3*n*n, dtype=torch.uint8).reshape(3, n, n)
    mask = torch.zeros((1,n,n), dtype=torch.uint8)
    mask[:, 1:3, 2:6] = 1
    b = xyxy_to_xywh(torch.tensor([[2.,1.,6.,3.]]), n)
    for code in range(8):
        im, bb = transform(image, b, code)
        assert torch.equal(im.flatten().sort().values, image.flatten().sort().values)
        mm, _ = transform(mask, b, code)
        y, x = torch.where(mm[0] != 0)
        expected = torch.tensor([[x.min(), y.min(), x.max()+1, y.max()+1]], dtype=torch.float32)
        assert torch.allclose(xywh_to_xyxy(bb, n), expected)
        assert torch.allclose(bb[:,2]*bb[:,3], b[:,2]*b[:,3])
        assert transform(image, torch.empty(0,4), code)[1].shape == (0,4)
        # Verify each color channel is unchanged apart from spatial position.
        for c in range(3):
            assert torch.equal(im[c].flatten().sort().values,image[c].flatten().sort().values)
    for regime, codes in REGIMES.items():
        for stem in ('1','123','999'):
            for block in range(3):
                assert set(code_for(regime,1004,stem,block*len(codes)+j) for j in range(len(codes))) == set(codes)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)/'a.jpg'; p.touch()
        audit = AugmentationAudit([p], 'd4', 1004, 1)
        audit.apply(torch.zeros((3,SIZE,SIZE)), torch.empty(0,4), p, 0)
        try:
            audit.apply(torch.zeros((3,SIZE,SIZE)), torch.empty(0,4), p, 0)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Duplicate training visit not detected')
        audit.finish(Path(d)/'counts.csv')
    print('PASS: 8 pixel permutations, 8 exact box mappings, area and per-channel pixel preservation, empty boxes, balanced schedule, duplicate detection.')


# Presets are candidate settings, not claimed optimal. Each increment is explicit.


def configuration(a):
    return frozen_config()['models'][a.model]['optimization'].copy()


def config_id(c):
    return hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:12]


def split_native_groups(optimizer, backbone_ids, factor):
    """Split existing native decay/bias/norm groups before scheduler construction."""
    groups=[]; all_ids=[]; region_counts=Counter()
    for group in optimizer.param_groups:
        for region in ('head','backbone'):
            params=[p for p in group['params'] if (id(p) in backbone_ids)==(region=='backbone')]
            if not params: continue
            g=dict(group,params=params,region=region)
            if region=='backbone':
                g['lr']*=factor
                if 'initial_lr' in g: g['initial_lr']*=factor
            groups.append(g); all_ids.extend(map(id,params)); region_counts[region]+=sum(p.numel() for p in params if p.requires_grad)
    before=[id(p) for g in optimizer.param_groups for p in g['params']]
    if len(set(all_ids))!=len(all_ids) or sorted(before)!=sorted(all_ids) or not all(region_counts[r]>0 for r in ('head','backbone')):
        raise RuntimeError('Invalid backbone/head parameter partition')
    optimizer.param_groups[:]=groups
    return optimizer


def optimizer_info(opt):
    return [dict(region=g.get('region','native'), lr=float(g.get('initial_lr',g['lr'])),
                 weight_decay=float(g.get('weight_decay',0)), betas=list(g['betas']) if 'betas' in g else None,
                 momentum=g.get('momentum'), trainable_parameters=sum(p.numel() for p in g['params'] if p.requires_grad)) for g in opt.param_groups]


def track_steps(opt, counter):
    # A post-step hook counts actual optimizer.step calls, excluding AMP-skipped steps.
    def hook(*args, **kwargs): counter['updates']+=1
    return opt.register_step_post_hook(hook)



def run_for(a, protocol):
    return checkpoint(a.model,a.seed,a.pilot).parent.parent


def verify_initial(record):
    spec=frozen_config()['models'][record['model']]
    if record['initial_weights']['sha256']!=spec['initial_weights_sha256']:
        raise RuntimeError('Initial weights do not match optimization-stage bytes')


def verify_effective(record, final=False):
    spec=frozen_config()['models'][record['model']]
    for actual,expected in [('effective_optimizer','effective_optimizer'),('optimizer_groups','effective_optimizer_groups')]:
        if record[actual]!=spec[expected]: raise RuntimeError(f'Effective training mismatch: {actual}')
    if final and record['optimizer_initial_lrs']!=spec['effective_initial_lrs']: raise RuntimeError('Initial LR mismatch')
    if record['model']!='faster_rcnn' and record['effective_warmup_bias_lr']!=spec['effective_warmup_bias_lr']: raise RuntimeError('Warmup mismatch')


def finish_record(run, record, audit, protocol, prov):
    from validate_protocol import validate_dataset
    hist=run/'common_validation.csv'; ck=run/'weights/selected.pt'
    audit.finish(run/'augmentation_counts.csv')
    epoch,key=prov.selection(hist,record['training_epochs'])
    if epoch!=record.pop('actual_selected_epoch'): raise RuntimeError('Checkpoint selection inconsistency')
    if prov.hashes(prov.TRAIN_FILES)!=record['source_hashes'] or prov.environment()!=record['environment'] or validate_dataset()!=record['partition_hashes']: raise RuntimeError('Source, dataset or environment changed')
    if protocol.file_hash(record['initial_weights']['path'])!=record['initial_weights']['sha256']: raise RuntimeError('Pretrained weights changed')
    verify_initial(record); verify_effective(record,True)
    record.update(status='completed',selected_epoch=epoch,validation_AP50=key[0],validation_AP50_95=key[1],selected_checkpoint_sha256=protocol.file_hash(ck),validation_history_sha256=protocol.file_hash(hist),augmentation_counts_sha256=protocol.file_hash(run/'augmentation_counts.csv'),optimizer_update_history_sha256=protocol.file_hash(run/'optimizer_updates.csv'),completed_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    prov.verify_training_histories(run,record)
    prov.atomic_json(run/'training_status.json',record)
    prov.atomic_json(run/'checkpoint_selection.json',record)
    print(f'FROZEN selected epoch {epoch}: AP50={key[0]:.6f}, AP50-95={key[1]:.6f}; {run}',flush=True)


def train_ultralytics(a, run, audit, record, protocol, prov):
    import ultralytics
    from ultralytics import YOLO, RTDETR
    from train_ultralytics import ControlledYOLOTrainer, ControlledRTDETRTrainer, disable_hidden_augmentations
    from unified_evaluator import evaluate, model_from_checkpoint
    if ultralytics.__version__ != '8.3.173':
        raise RuntimeError('Use the frozen Ultralytics 8.3.173 environment')

    c=configuration(a)
    updates={'updates':0}; step_rows=[]

    class StudyMixin:
        def build_optimizer(self, model, name='auto', lr=.001, momentum=.9, decay=1e-5, iterations=1e5):
            opt=super().build_optimizer(model,name=name,lr=lr,momentum=momentum,decay=decay,iterations=iterations)
            if c['backbone_factor']!=1:
                n=len(model.yaml['backbone'])
                if not 0<n<len(model.model): raise RuntimeError('Unexpected backbone definition')
                ids={id(p) for layer in model.model[:n] for p in layer.parameters()}
                split_native_groups(opt,ids,c['backbone_factor'])
            if c['beta2']!=.999:
                for g in opt.param_groups: g['betas']=(g['betas'][0],c['beta2'])
            self.study_step_hook=track_steps(opt,updates)
            return opt

        def optimizer_step(self):
            if c['clip_norm']==10.:
                return super().optimizer_step()
            self.scaler.unscale_(self.optimizer)
            if c['clip_norm']>0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),c['clip_norm'])
            self.scaler.step(self.optimizer); self.scaler.update(); self.optimizer.zero_grad()
            if self.ema: self.ema.update(self.model)

        def preprocess_batch(self, batch):
            # Apply before native normalization and any detector-specific batch handling.
            # Native validator uses its own preprocess, not this training method.
            imgs, boxes = batch['img'], batch['bboxes']
            idx = batch['batch_idx'].reshape(-1).long()
            paths = batch['im_file']
            if imgs.ndim != 4 or len(paths) != len(imgs) or len(idx) != len(boxes):
                raise RuntimeError('Unexpected Ultralytics detection batch format')
            if len(idx) and (idx.min() < 0 or idx.max() >= len(imgs)):
                raise RuntimeError('Invalid batch indices')
            for i, path in enumerate(paths):
                keep = idx == i
                im, bb = audit.apply(imgs[i], boxes[keep], path, int(self.epoch))
                imgs[i] = im
                boxes[keep] = bb
            return super().preprocess_batch(batch)

    class StudyYOLOTrainer(StudyMixin, ControlledYOLOTrainer):
        pass

    class StudyRTDETRTrainer(StudyMixin, ControlledRTDETRTrainer):
        pass

    # Use the verified original pretrained file; never download a replacement.
    weight_path=protocol.ROOT/'scripts_ajse_v2'/protocol.MODELS[a.model]
    if protocol.file_hash(weight_path)!=frozen_config()['models'][a.model]['initial_weights_sha256']: raise RuntimeError('Pretrained weights mismatch')
    wrapper = (RTDETR if a.model == 'rt_detr' else YOLO)(str(weight_path))
    initial = Path(wrapper.ckpt_path).resolve()
    record['initial_weights'] = {'path':str(initial), 'sha256':protocol.file_hash(initial)}
    verify_initial(record)
    wrapper.add_callback('on_pretrain_routine_end', disable_hidden_augmentations)
    # Match Phase 3D except all native flips are disabled and replaced by our shared operator.
    opts = dict(data=str(protocol.DATA_YAML), epochs=a.epochs, imgsz=SIZE, batch=8,
                seed=a.seed, workers=0, project=str(run.parent), name=run.name,
                exist_ok=False, pretrained=True, save=True, save_period=1, patience=0,
                device=a.device, amp=True, deterministic=a.model!='rt_detr', rect=False,
                multi_scale=False, close_mosaic=0, hsv_h=0., hsv_s=0., hsv_v=0.,
                degrees=0., translate=0., scale=0., shear=0., perspective=0., flipud=0.,
                fliplr=0., bgr=0., mosaic=0., mixup=0., cutmix=0., copy_paste=0., erasing=0.,
                conf=protocol.CONF_THRESH, iou=protocol.NMS_IOU, max_det=protocol.MAX_DETECTIONS,
                optimizer='AdamW' if a.model=='rt_detr' else 'auto')
    opts.update(optimizer=c['optimizer'],lr0=c['lr'],momentum=c['momentum'],weight_decay=c['weight_decay'],
                warmup_epochs=c['warmup_epochs'],warmup_bias_lr=c['warmup_bias_lr'],nbs=c['nbs'],
                cos_lr=c['scheduler']=='cosine',lrf=c['lrf'])
    def setup_log(trainer):
        record['effective_optimizer']=type(trainer.optimizer).__name__
        record['optimizer_groups']=optimizer_info(trainer.optimizer)
        record['effective_warmup_bias_lr']=float(trainer.args.warmup_bias_lr)
        verify_effective(record)
        print('Effective optimizer groups:',json.dumps(record['optimizer_groups']),flush=True)
        print('Nominal accumulation:',trainer.accumulate,flush=True)
        prov.atomic_json(run/'training_status.json',record)
    def epoch_log(trainer):
        e=int(trainer.epoch)+1
        step_rows.append([e,updates['updates'],updates['updates']-(step_rows[-1][1] if step_rows else 0),int(trainer.accumulate),json.dumps([float(g['lr']) for g in trainer.optimizer.param_groups])])
    wrapper.add_callback('on_pretrain_routine_end',setup_log)
    wrapper.add_callback('on_train_epoch_end',epoch_log)
    record['requested_training_options'] = opts
    # Ultralytics creates its own run directory; don't pre-create it.
    wrapper.train(trainer=StudyRTDETRTrainer if a.model=='rt_detr' else StudyYOLOTrainer, **opts)
    if Path(wrapper.trainer.save_dir).resolve() != run.resolve():
        raise RuntimeError('Unexpected Ultralytics output directory')
    if [r[0] for r in step_rows]!=list(range(1,a.epochs+1)): raise RuntimeError('Incomplete optimizer update history')
    with (run/'optimizer_updates.csv').open('x',newline='') as f:
        w=csv.writer(f); w.writerow(['epoch','cumulative_updates','updates_this_epoch','accumulation_end_epoch','group_lrs']); w.writerows(step_rows)
    # Record actual effective optimizer; native args.yaml/results.csv are also preserved.
    optimizer = wrapper.trainer.optimizer
    record['effective_optimizer'] = type(optimizer).__name__
    record['optimizer_initial_lrs'] = [g.get('initial_lr', g['lr']) for g in optimizer.param_groups]
    weights = run/'weights'
    epochs = sorted(weights.glob('epoch*.pt'), key=lambda p:int(p.stem[5:]))
    if [int(p.stem[5:]) for p in epochs] != list(range(a.epochs)):
        raise RuntimeError('Missing epoch checkpoints')
    device = torch.device('cpu' if a.device=='cpu' else f'cuda:{a.device}')
    best = None
    # The model is selected using the unchanged common evaluator and clean validation only.
    with (run/'common_validation.csv').open('x', newline='') as f:
        w=csv.writer(f); w.writerow(['checkpoint','mAP50','mAP5095'])
        for i,p in enumerate(epochs):
            model = model_from_checkpoint(a.model,p,device)
            metrics = evaluate(a.model,model,protocol.DATASET/'val/images',protocol.DATASET/'val/labels',device,batch=8,expected_count=172)
            key = (metrics['mAP50'],metrics['mAP5095'])
            if not all(math.isfinite(x) and 0<=x<=1 for x in key):
                raise RuntimeError('Invalid validation AP')
            w.writerow([p.name,*key]); f.flush()
            if best is None or key > best:
                best=key; shutil.copy2(p,weights/'selected.pt'); record['actual_selected_epoch']=i+1
            del model
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            print(f'Common val epoch {i+1}/{a.epochs}: {key[0]:.5f}, {key[1]:.5f}', flush=True)
    finish_record(run, record, audit, protocol, prov)


def train_faster(a, run, audit, record, protocol, prov):
    from train_faster_rcnn import YoloToFasterRCNNDataset, collate_fn
    from unified_evaluator import evaluate, build_frcnn
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
    from tqdm import tqdm
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    device=torch.device('cpu' if a.device=='cpu' else f'cuda:{a.device}')

    class StudyDataset(YoloToFasterRCNNDataset):
        epoch=0
        def __getitem__(self, idx):
            image,target=super().__getitem__(idx)  # native augment=False
            boxes=xyxy_to_xywh(target['boxes'], SIZE)
            image,boxes=audit.apply(image,boxes,self.img_paths[idx],self.epoch)
            target['boxes']=xywh_to_xyxy(boxes,SIZE).clamp(0,SIZE)
            b=target['boxes']; target['area']=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
            return image,target

    train_ds=StudyDataset(protocol.DATASET/'train/images',protocol.DATASET/'train/labels',SIZE,augment=False)
    if len(train_ds)!=807: raise RuntimeError('Unexpected training count')
    loader=torch.utils.data.DataLoader(train_ds,batch_size=8,shuffle=True,num_workers=0,collate_fn=collate_fn,pin_memory=device.type=='cuda')
    weights=run/'weights'; weights.mkdir(parents=True,exist_ok=False)
    url=FasterRCNN_ResNet50_FPN_Weights.DEFAULT.url
    initial=(Path(torch.hub.get_dir())/'checkpoints'/url.rsplit('/',1)[-1]).resolve()
    record['initial_weights']={'url':url,'path':str(initial),'sha256':protocol.file_hash(initial)}
    verify_initial(record)
    model=build_frcnn().to(device)
    c=configuration(a)
    record['requested_training_options']=dict(c,epochs=a.epochs,batch=8,imgsz=SIZE,workers=0,seed=a.seed,amp=device.type=='cuda')
    def check_shape(module,args):
        if tuple(args[0].shape[-2:])!=(SIZE,SIZE): raise RuntimeError('Faster R-CNN input shape mismatch')
    model.backbone.register_forward_pre_hook(check_shape)
    params=[p for p in model.parameters() if p.requires_grad]
    if c['optimizer']=='SGD':
        optimizer=torch.optim.SGD(params,lr=c['lr'],momentum=c['momentum'],weight_decay=c['weight_decay'])
    else:
        optimizer=torch.optim.AdamW(params,lr=c['lr'],betas=(c['momentum'],c['beta2']),weight_decay=c['weight_decay'])
    if c['backbone_factor']!=1:
        split_native_groups(optimizer,{id(p) for p in model.backbone.parameters()},c['backbone_factor'])
    base_lrs=[float(g['lr']) for g in optimizer.param_groups]
    record['effective_optimizer']=type(optimizer).__name__; record['optimizer_initial_lrs']=base_lrs
    record['optimizer_groups']=optimizer_info(optimizer)
    verify_effective(record,True)
    prov.atomic_json(run/'training_status.json',record)
    updates={'updates':0}; hook=track_steps(optimizer,updates)
    accum=c['nbs']//8
    warmup_steps=math.ceil(c['warmup_epochs']*len(loader))
    def lr_factor(e, i):
        # Match the historical cosine schedule when warmup is disabled.
        progress=e/a.epochs
        decay=(1+math.cos(math.pi*progress))/2 if c['scheduler']=='cosine' else 1-progress
        factor=c['lrf']+(1-c['lrf'])*decay
        if warmup_steps: factor*=min(1.,(e*len(loader)+i+1)/warmup_steps)
        return factor
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    best=None
    with (run/'common_validation.csv').open('x',newline='') as f, (run/'training_losses.csv').open('x',newline='') as loss_file, (run/'optimizer_updates.csv').open('x',newline='') as update_file:
        w=csv.writer(f); w.writerow(['epoch','mAP50','mAP5095'])
        lw=csv.writer(loss_file); lw.writerow(['epoch','train_loss','lr'])
        uw=csv.writer(update_file); uw.writerow(['epoch','cumulative_updates','updates_this_epoch','accumulation_end_epoch','group_lrs'])
        for e in range(a.epochs):
            train_ds.epoch=e; model.train(); total=0.; previous=updates['updates']; optimizer.zero_grad()
            for i,(images,targets) in enumerate(tqdm(loader,desc=f'Epoch {e+1}/{a.epochs}')):
                for g,base in zip(optimizer.param_groups,base_lrs): g['lr']=base*lr_factor(e,i)
                lr=optimizer.param_groups[0]['lr']
                group_start=(i//accum)*accum
                group_len=min(accum,len(loader)-group_start)
                images=[im.to(device) for im in images]
                targets=[{k:v.to(device) for k,v in t.items()} for t in targets]
                with torch.amp.autocast('cuda',enabled=device.type=='cuda'):
                    loss=sum(model(images,targets).values())
                if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
                scaler.scale(loss/group_len).backward()
                if (i+1)%accum==0 or i+1==len(loader):
                    if c['clip_norm']>0:
                        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(params,c['clip_norm'])
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
                total+=loss.item()
            uw.writerow([e+1,updates['updates'],updates['updates']-previous,accum,json.dumps([float(g['lr']) for g in optimizer.param_groups])]); update_file.flush()
            metrics=evaluate('faster_rcnn',model,protocol.DATASET/'val/images',protocol.DATASET/'val/labels',device,batch=8,expected_count=172)
            key=(metrics['mAP50'],metrics['mAP5095'])
            if not all(math.isfinite(x) and 0<=x<=1 for x in key): raise RuntimeError('Invalid validation AP')
            w.writerow([e+1,*key]); f.flush(); lw.writerow([e+1,total/len(loader),lr]); loss_file.flush()
            torch.save(model.state_dict(),weights/'last.pt')
            if best is None or key>best:
                best=key; torch.save(model.state_dict(),weights/'selected.pt'); record['actual_selected_epoch']=e+1
            print(f'Epoch {e+1}: loss={total/len(loader):.5f}, common AP50={key[0]:.5f}, AP50-95={key[1]:.5f}',flush=True)
    finish_record(run,record,audit,protocol,prov)


def train_one(a):
    import benchmark_protocol as p
    import provenance as prov
    from validate_protocol import validate_dataset
    if p.VERSION!='1.3.0-ajse-draft' or p.IMG_SIZE!=SIZE: raise RuntimeError('Wrong protocol')
    frozen=p.frozen_config(); spec=frozen['models'][a.model]
    if a.seed not in p.TRAIN_SEEDS or (a.pilot and a.seed!=p.PILOT_SEED) or a.epochs!=(1 if a.pilot else frozen['epochs']) or a.device!=frozen['device'] or a.regime!=frozen['regime']: raise RuntimeError('Non-frozen training options')
    if config_id(configuration(a))!=spec['config_id']: raise RuntimeError('Configuration ID mismatch')
    if not torch.cuda.is_available() or 'RTX 5080' not in torch.cuda.get_device_name(int(a.device)): raise RuntimeError('Expected RTX 5080 CUDA workstation')
    if prov.environment()!=frozen['environment']: raise RuntimeError('Software environment differs from optimization')
    if not a.pilot: prov.verify_smoke_gate(a.smoke_run)
    partition_hashes=validate_dataset()
    run=run_for(a,p)
    if run.exists():
        prov.verify_selection(a.model,a.seed,a.pilot,partition_hashes)
        print('SKIPPED: existing completed run verified',run,flush=True); return
    run.parent.mkdir(parents=True,exist_ok=True)
    required=35 if a.model=='rt_detr' else 5
    if shutil.disk_usage(run.parent).free/2**30<required: raise RuntimeError(f'Insufficient free space (minimum {required} GiB)')
    audit=AugmentationAudit(p.image_paths(p.DATASET/'train/images'),a.regime,a.seed,a.epochs)
    record=dict(status='running',purpose='frozen_final_training' if not a.pilot else 'validation_only_pilot',version=p.VERSION,model=a.model,training_seed=a.seed,training_epochs=a.epochs,pilot=a.pilot,device=a.device,regime=a.regime,optimization=configuration(a),config_id=spec['config_id'],source_hashes=prov.hashes(prov.TRAIN_FILES),environment=prov.environment(),partition_hashes=partition_hashes,frozen_config_sha256=p.FROZEN_CONFIG_SHA256,augmentation_codes=list(REGIMES[a.regime]),schedule='balanced per-image block permutations: SHA256(agro-d4-v1|regime|seed|stem|block|code)',selection_metric='AP50 then AP50-95 then earliest epoch',started_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    os.environ['WANDB_MODE']='disabled'
    try:
        if a.model=='faster_rcnn': train_faster(a,run,audit,record,p,prov)
        else: train_ultralytics(a,run,audit,record,p,prov)
    except BaseException as exc:
        if run.is_dir():
            record.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc))
            prov.atomic_json(run/'training_status.json',record)
        raise


def main(fixed_model=None):
    p=argparse.ArgumentParser(description=__doc__)
    if fixed_model is None: p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--pilot',action='store_true'); p.add_argument('--epochs',type=int,default=None)
    p.add_argument('--smoke-run',type=Path); p.add_argument('--device',choices=['0'],default='0')
    a=p.parse_args()
    if fixed_model is not None: a.model=fixed_model
    if a.epochs is None: a.epochs=1 if a.pilot else 100
    a.regime='d4'
    if not a.pilot and a.smoke_run is None: p.error('--smoke-run required for final training')
    train_one(a)

if __name__=='__main__': main()
